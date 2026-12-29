#!/usr/bin/env python3
"""4-phase Same-Vocab 12.6x Teacher Distillation + DPO + Strict-Argument SLCA-GRPO pipeline
for Ayo-Nano-Universal v6 (<100 MB SmolLM2-135M on Colab T4 15GB VRAM).

Resumable phases (each skips cleanly if `<phase_dir>/config.json` already exists):
  Phase A       : Fine-tune same-vocab teacher (SmolLM2-1.7B-Instruct LoRA -> teacher_1.7b_merged)
  Phase B Stg 1 : Top-K Forward-KL Logit Distillation + CE SFT (SmolLM2-135M -> stage1_distill_sft)
  Phase B Stg 2 : Balanced Argument-Precision + SecAlign DPO (stage1_distill_sft -> stage2_dpo)
  Phase B Stg 3 : Strict-Argument SLCA-GRPO RL (arXiv:2609.29050 -> stage3_slca_grpo + DONE)
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import random
import re
import shutil
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup


TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
TOOL_CALL_SLCA_RE = re.compile(r"<tool_call>.*?(?:</tool_call>|$)", re.DOTALL)
LORA_TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


# ---------------------------------------------------------------------------
# Shared Checkpoint, Jinja, Batching & Optimizer Helpers
# ---------------------------------------------------------------------------

def load_and_verify_jinja(jinja_path: Path) -> str:
    if not jinja_path.exists():
        raise FileNotFoundError(f"Jinja template not found: {jinja_path}")
    jinja_template = jinja_path.read_text(encoding="utf-8")
    for marker in ("<tools>", "<tool_call>", "<tool_response>", "<|im_start|>assistant"):
        if marker not in jinja_template:
            raise ValueError(f"Jinja template {jinja_path} missing expected marker {marker!r}")
    return jinja_template


def verify_tokenizer_jinja(tokenizer, jinja_template: str) -> None:
    tokenizer.chat_template = jinja_template
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    probe_tools = [
        {
            "type": "function",
            "function": {
                "name": "probe_fn",
                "description": "Probe.",
                "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]},
            },
        }
    ]
    rendered = tokenizer.apply_chat_template(
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "", "tool_calls": [{"name": "probe_fn", "arguments": {"x": 1}}]},
        ],
        tools=probe_tools,
        tokenize=False,
        add_generation_prompt=False,
    )
    if "<tools>" not in rendered or "<tool_call>" not in rendered or "<|im_start|>assistant" not in rendered:
        raise RuntimeError(f"Chat template sanity render failed:\n{rendered}")


def save_hf_checkpoint(model, tokenizer, jinja_template: str, save_dir: Path) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    (save_dir / "chat_template.jinja").write_text(jinja_template, encoding="utf-8")
    tc_path = save_dir / "tokenizer_config.json"
    tc = json.loads(tc_path.read_text(encoding="utf-8"))
    tc["chat_template"] = jinja_template
    tc_path.write_text(json.dumps(tc, indent=2), encoding="utf-8")
    print(f"Saved HF model + native Jinja template -> {save_dir}", flush=True)


def build_masked_example(
    tokenizer, row: dict, max_len: int, asst_hdr: list[int], im_end_ids: list[int]
) -> dict | None:
    tools = row.get("tools") or None
    msgs = row["messages"]
    try:
        full_text = tokenizer.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=False)
    except Exception:
        return None

    enc = tokenizer(full_text, truncation=True, max_length=max_len, add_special_tokens=False)
    input_ids = enc["input_ids"]
    if len(input_ids) < 12 or len(input_ids) >= max_len:
        return None

    labels = [-100] * len(input_ids)
    hdr_len = len(asst_hdr)
    end_len = len(im_end_ids)

    i = 0
    n = len(input_ids)
    has_target = False
    while i < n:
        if i + hdr_len <= n and input_ids[i : i + hdr_len] == asst_hdr:
            j = i + hdr_len
            while j < n:
                labels[j] = input_ids[j]
                has_target = True
                if j + end_len <= n and input_ids[j : j + end_len] == im_end_ids:
                    for k in range(end_len):
                        labels[j + k] = input_ids[j + k]
                    j += end_len
                    break
                j += 1
            i = j
        else:
            i += 1

    if not has_target:
        return None
    return {"input_ids": input_ids, "labels": labels, "len": len(input_ids)}


def make_length_batches(examples: list[dict], max_batch_size: int, max_tokens: int, seed: int) -> list[list[int]]:
    rng = random.Random(seed)
    order = sorted(range(len(examples)), key=lambda i: examples[i]["len"] + rng.randint(-16, 16))
    batches: list[list[int]] = []
    cur: list[int] = []
    cur_max = 0
    for idx in order:
        l = examples[idx]["len"]
        new_max = max(cur_max, l)
        if cur and (len(cur) >= max_batch_size or new_max * (len(cur) + 1) > max_tokens):
            batches.append(cur)
            cur = [idx]
            cur_max = l
        else:
            cur.append(idx)
            cur_max = new_max
    if cur:
        batches.append(cur)
    rng.shuffle(batches)
    return batches


def collate_batch(
    examples: list[dict], indices: list[int], pad_id: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_l = max(examples[i]["len"] for i in indices)
    max_l = ((max_l + 7) // 8) * 8
    ids, mask, labs = [], [], []
    for i in indices:
        ex = examples[i]
        l = ex["len"]
        pad_n = max_l - l
        ids.append(ex["input_ids"] + [pad_id] * pad_n)
        mask.append([1] * l + [0] * pad_n)
        labs.append(ex["labels"] + [-100] * pad_n)
    return (
        torch.tensor(ids, dtype=torch.long, device=device),
        torch.tensor(mask, dtype=torch.long, device=device),
        torch.tensor(labs, dtype=torch.long, device=device),
    )


def optimizer_step_with_scaler(
    scaler: torch.amp.GradScaler,
    optimizer: torch.optim.Optimizer,
    scheduler,
    params,
    max_grad_norm: float = 1.0,
) -> bool:
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
    scale_before = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    stepped = scaler.get_scale() >= scale_before
    if stepped:
        scheduler.step()
    return stepped


def free_cuda_memory(*objs) -> None:
    for o in objs:
        del o
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Lightweight Native LoRA Fallback (used only if `peft` is unavailable)
# ---------------------------------------------------------------------------

class NativeLoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 32, lora_alpha: int = 64, lora_dropout: float = 0.05):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = r
        self.scaling = lora_alpha / float(r)
        self.dropout = nn.Dropout(p=lora_dropout) if lora_dropout > 0.0 else nn.Identity()
        dev = base.weight.device
        # Keep trainable LoRA weights in FP32 so GradScaler never sees FP16 grads
        self.lora_A = nn.Parameter(torch.empty((r, base.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        x_d = self.dropout(x).to(self.lora_A.dtype)
        lora_out = F.linear(F.linear(x_d, self.lora_A), self.lora_B) * self.scaling
        return out + lora_out.to(out.dtype)

    @torch.no_grad()
    def merge_to_linear(self) -> nn.Linear:
        delta = (self.lora_B @ self.lora_A) * self.scaling
        self.base.weight.data.add_(delta.to(self.base.weight.dtype))
        return self.base


def _attach_native_lora(model: nn.Module, r: int = 32, lora_alpha: int = 64, lora_dropout: float = 0.05) -> nn.Module:
    for p in model.parameters():
        p.requires_grad_(False)

    def _replace(parent: nn.Module) -> None:
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear) and name in LORA_TARGET_MODULES:
                setattr(parent, name, NativeLoRALinear(child, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout))
            else:
                _replace(child)

    _replace(model)
    return model


def _merge_native_lora(model: nn.Module) -> nn.Module:
    def _unwrap(parent: nn.Module) -> None:
        for name, child in list(parent.named_children()):
            if isinstance(child, NativeLoRALinear):
                setattr(parent, name, child.merge_to_linear())
            else:
                _unwrap(child)

    _unwrap(model)
    return model


# ---------------------------------------------------------------------------
# Phase A: Fine-Tune Same-Vocab Teacher (SmolLM2-1.7B-Instruct LoRA)
# ---------------------------------------------------------------------------

def run_phase_a_teacher(
    teacher_model_id: str,
    jinja_template: str,
    raw_rows: list[dict],
    out_dir: Path,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_fp16: bool,
    epochs: int = 1,
    lr: float = 2e-4,
    max_batch_size: int = 4,
    max_batch_tokens: int = 3072,
    grad_accum: int = 2,
    max_len: int = 1536,
    seed: int = 42,
    max_opt_steps: int | None = None,
    prefer_4bit: bool = True,
) -> Path:
    teacher_dir = out_dir / "teacher_1.7b_merged"
    if (teacher_dir / "config.json").exists():
        print(f"\n=== PHASE A SKIPPED (found {teacher_dir / 'config.json'}) ===", flush=True)
        return teacher_dir

    print(f"\n=== PHASE A: Fine-Tune Same-Vocab Teacher ({teacher_model_id} -> {teacher_dir}) ===", flush=True)
    use_cuda = device.type == "cuda"

    tokenizer = AutoTokenizer.from_pretrained(teacher_model_id)
    verify_tokenizer_jinja(tokenizer, jinja_template)
    asst_hdr = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    im_end_ids = tokenizer.encode("<|im_end|>", add_special_tokens=False)

    encoded = []
    kept_src: Counter[str] = Counter()
    skipped = 0
    for r in raw_rows:
        ex = build_masked_example(tokenizer, r, max_len, asst_hdr, im_end_ids)
        if ex is None:
            skipped += 1
        else:
            encoded.append(ex)
            kept_src[r.get("source", "unknown")] += 1
    if not encoded:
        raise ValueError("Phase A: zero valid examples after tokenization/masking.")
    avg_len = sum(e["len"] for e in encoded) / len(encoded)
    print(f"Teacher SFT prepared {len(encoded)} rows (skipped {skipped}), avg_len={avg_len:.1f} tok", flush=True)

    peft_available = False
    bnb_available = False
    try:
        from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training  # type: ignore
        peft_available = True
    except ImportError:
        pass
    try:
        import bitsandbytes  # type: ignore # noqa: F401
        from transformers import BitsAndBytesConfig
        bnb_available = True
    except ImportError:
        pass

    used_4bit = False
    if use_cuda and prefer_4bit and peft_available and bnb_available:
        print("Loading teacher in 4-bit NF4 QLoRA (bitsandbytes + peft)...", flush=True)
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=amp_dtype,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(teacher_model_id, quantization_config=bnb_cfg, device_map="auto")
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        used_4bit = True
    else:
        base_dtype = amp_dtype if use_cuda else torch.float32
        print(f"Loading teacher in {base_dtype} + gradient checkpointing (4-bit off/unavailable)...", flush=True)
        model = AutoModelForCausalLM.from_pretrained(teacher_model_id, dtype=base_dtype).to(device)
        if hasattr(model, "activation_checkpointing_enable"):
            model.activation_checkpointing_enable()
        else:
            model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    model.config.use_cache = False

    if peft_available:
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=32,
            lora_alpha=64,
            lora_dropout=0.05,
            target_modules=list(LORA_TARGET_MODULES),
            bias="none",
        )
        model = get_peft_model(model, lora_cfg)
        # Ensure all trainable LoRA params are FP32 for safe GradScaler unscaling
        for p in model.parameters():
            if p.requires_grad and p.dtype != torch.float32:
                p.data = p.data.float()
        model.print_trainable_parameters()
    else:
        print("`peft` not installed; using built-in NativeLoRALinear (r=32, alpha=64).", flush=True)
        model = _attach_native_lora(model, r=32, lora_alpha=64, lora_dropout=0.05)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable_params)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"Teacher trainable params: {n_train:,} / {n_total:,} ({100.0 * n_train / max(1, n_total):.2f}%)", flush=True)

    epoch_batches = [
        make_length_batches(encoded, max_batch_size, max_batch_tokens, seed + ep)
        for ep in range(epochs)
    ]
    total_micro = sum(len(b) for b in epoch_batches)
    total_steps = math.ceil(total_micro / grad_accum)
    if max_opt_steps is not None:
        total_steps = min(total_steps, max_opt_steps)
    warmup_steps = max(1, int(0.05 * total_steps))

    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=max(1, total_steps)
    )

    model.train()
    opt_step = 0
    running_loss = 0.0
    running_cnt = 0
    micro_in_accum = 0
    t_train = time.time()
    optimizer.zero_grad(set_to_none=True)
    stop_early = False

    for ep, batches in enumerate(epoch_batches):
        if stop_early:
            break
        for bi, b_idx in enumerate(batches):
            ids, mask, labs = collate_batch(encoded, b_idx, tokenizer.pad_token_id, device)
            is_last_micro = (ep == len(epoch_batches) - 1) and (bi == len(batches) - 1)
            accum_denom = (micro_in_accum + 1) if (is_last_micro and (micro_in_accum + 1) < grad_accum) else grad_accum

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                out = model(input_ids=ids, attention_mask=mask, labels=labs)
                loss = out.loss / accum_denom

            scaler.scale(loss).backward()
            raw_loss = float(out.loss.detach().item())
            if math.isfinite(raw_loss):
                running_loss += raw_loss
                running_cnt += 1
            micro_in_accum += 1

            if micro_in_accum == grad_accum or is_last_micro:
                optimizer_step_with_scaler(scaler, optimizer, scheduler, trainable_params, max_grad_norm=1.0)
                opt_step += 1
                micro_in_accum = 0

                if opt_step % 25 == 0 or opt_step == total_steps:
                    elapsed = time.time() - t_train
                    sec_per = elapsed / max(1, opt_step)
                    eta = sec_per * max(0, total_steps - opt_step)
                    print(
                        f"Teacher step {opt_step:4d}/{total_steps} | loss={running_loss / max(1, running_cnt):.4f} | "
                        f"lr={scheduler.get_last_lr()[0]:.2e} | {sec_per:.2f}s/step | eta={eta:.0f}s",
                        flush=True,
                    )
                    running_loss = 0.0
                    running_cnt = 0

                if max_opt_steps is not None and opt_step >= max_opt_steps:
                    stop_early = True
                    break

    # Merge LoRA cleanly and save FP16 merged teacher
    if used_4bit:
        # Save adapter, free 4-bit base, and merge onto clean FP16 base to avoid NF4 dequantization loss
        from peft import PeftModel  # type: ignore

        adapter_tmp = out_dir / "_teacher_lora_tmp"
        model.save_pretrained(adapter_tmp)
        free_cuda_memory(model, optimizer, scheduler, scaler, trainable_params)
        clean_base = AutoModelForCausalLM.from_pretrained(teacher_model_id, dtype=amp_dtype).to(device)
        merged_teacher = PeftModel.from_pretrained(clean_base, adapter_tmp).merge_and_unload()
        save_hf_checkpoint(merged_teacher, tokenizer, jinja_template, teacher_dir)
        shutil.rmtree(adapter_tmp, ignore_errors=True)
        free_cuda_memory(merged_teacher, clean_base)
    else:
        if peft_available:
            merged_teacher = model.merge_and_unload()
        else:
            merged_teacher = _merge_native_lora(model)
        if use_cuda:
            merged_teacher = merged_teacher.to(dtype=amp_dtype)
        save_hf_checkpoint(merged_teacher, tokenizer, jinja_template, teacher_dir)
        free_cuda_memory(merged_teacher, model, optimizer, scheduler, scaler, trainable_params)

    print(f"Phase A Teacher done in {time.time() - t_train:.1f}s -> {teacher_dir}", flush=True)
    return teacher_dir


# ---------------------------------------------------------------------------
# Phase B Stage 1: Top-K Forward-KL Logit Distillation SFT (SmolLM2-135M)
# ---------------------------------------------------------------------------

def compute_topk_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    top_k: int = 64,
    temperature: float = 1.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Compute (total_loss, ce_loss, kl_loss) on shifted assistant tokens (labels != -100).

    Uses exact full-vocab logsumexp for both teacher and student probabilities at teacher's top-K indices,
    matching GKD-style Top-K Forward KL: `kl_loss = (p_T_topk * (log_p_T_topk - log_p_S_topk)).sum(-1).mean() * T^2`.
    """
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels != -100
    if not bool(valid_mask.any().item()):
        return None

    targets = shift_labels[valid_mask]  # (N,)
    s_valid = student_logits[:, :-1, :][valid_mask].float()  # (N, V)
    ce_loss = F.cross_entropy(s_valid, targets)

    with torch.no_grad():
        t_valid = teacher_logits[:, :-1, :][valid_mask].float() / temperature  # (N, V)
        t_lse = torch.logsumexp(t_valid, dim=-1, keepdim=True)  # (N, 1)
        k = min(top_k, t_valid.size(-1))
        topk_vals, topk_idx = torch.topk(t_valid, k=k, dim=-1)  # (N, K)
        log_p_t_topk = topk_vals - t_lse  # (N, K)
        p_t_topk = torch.exp(log_p_t_topk)  # (N, K)

    s_scaled = s_valid / temperature  # (N, V)
    s_lse = torch.logsumexp(s_scaled, dim=-1, keepdim=True)  # (N, 1)
    log_p_s_topk = torch.gather(s_scaled, dim=-1, index=topk_idx) - s_lse  # (N, K)

    kl_loss = (p_t_topk * (log_p_t_topk - log_p_s_topk)).sum(dim=-1).mean() * (temperature * temperature)
    total_loss = 0.5 * ce_loss + 0.5 * kl_loss
    return total_loss, ce_loss, kl_loss


def run_phase_b_stage1_distill(
    teacher_dir: Path,
    student_model_id: str,
    jinja_template: str,
    raw_rows: list[dict],
    out_dir: Path,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_fp16: bool,
    epochs: int = 2,
    lr: float = 1.5e-4,
    max_batch_size: int = 8,
    max_batch_tokens: int = 4096,
    grad_accum: int = 2,
    max_len: int = 1536,
    top_k: int = 64,
    temperature: float = 1.5,
    seed: int = 42,
    max_opt_steps: int | None = None,
) -> Path:
    stage1_dir = out_dir / "stage1_distill_sft"
    if (stage1_dir / "config.json").exists():
        print(f"\n=== PHASE B STAGE 1 SKIPPED (found {stage1_dir / 'config.json'}) ===", flush=True)
        return stage1_dir

    print(f"\n=== PHASE B STAGE 1: Top-K KL Distillation SFT ({teacher_dir.name} -> {student_model_id}) ===", flush=True)
    use_cuda = device.type == "cuda"

    tokenizer = AutoTokenizer.from_pretrained(student_model_id)
    verify_tokenizer_jinja(tokenizer, jinja_template)
    asst_hdr = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    im_end_ids = tokenizer.encode("<|im_end|>", add_special_tokens=False)

    teacher_dtype = amp_dtype if use_cuda else torch.float32
    teacher = AutoModelForCausalLM.from_pretrained(str(teacher_dir), dtype=teacher_dtype).to(device)
    teacher.eval()
    teacher.config.use_cache = False
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = AutoModelForCausalLM.from_pretrained(student_model_id, dtype=torch.float32).to(device)
    student.config.use_cache = False
    student.train()

    if teacher.config.vocab_size != student.config.vocab_size:
        raise ValueError(
            f"Vocab mismatch! teacher={teacher.config.vocab_size} vs student={student.config.vocab_size}"
        )
    print(f"Verified same-vocab distillation: vocab_size={student.config.vocab_size}, top_k={top_k}, T={temperature}", flush=True)

    encoded = []
    skipped = 0
    for r in raw_rows:
        ex = build_masked_example(tokenizer, r, max_len, asst_hdr, im_end_ids)
        if ex is None:
            skipped += 1
        else:
            encoded.append(ex)
    if not encoded:
        raise ValueError("Phase B Stage 1: zero valid examples after tokenization/masking.")
    print(f"Distill SFT prepared {len(encoded)} rows (skipped {skipped})", flush=True)

    epoch_batches = [
        make_length_batches(encoded, max_batch_size, max_batch_tokens, seed + 100 + ep)
        for ep in range(epochs)
    ]
    total_micro = sum(len(b) for b in epoch_batches)
    total_steps = math.ceil(total_micro / grad_accum)
    if max_opt_steps is not None:
        total_steps = min(total_steps, max_opt_steps)
    warmup_steps = max(1, int(0.05 * total_steps)) if total_steps < 20 else max(20, int(0.05 * total_steps))

    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    optimizer = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=max(1, total_steps)
    )

    opt_step = 0
    run_tot, run_ce, run_kl, run_cnt = 0.0, 0.0, 0.0, 0
    micro_in_accum = 0
    t_train = time.time()
    optimizer.zero_grad(set_to_none=True)
    stop_early = False

    for ep, batches in enumerate(epoch_batches):
        if stop_early:
            break
        for bi, b_idx in enumerate(batches):
            ids, mask, labs = collate_batch(encoded, b_idx, tokenizer.pad_token_id, device)
            is_last_micro = (ep == len(epoch_batches) - 1) and (bi == len(batches) - 1)
            accum_denom = (micro_in_accum + 1) if (is_last_micro and (micro_in_accum + 1) < grad_accum) else grad_accum

            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                    t_logits = teacher(input_ids=ids, attention_mask=mask).logits

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                s_logits = student(input_ids=ids, attention_mask=mask).logits

            losses = compute_topk_kl_loss(s_logits, t_logits, labs, top_k=top_k, temperature=temperature)
            del t_logits
            if losses is None:
                continue
            loss, ce_l, kl_l = losses

            scaler.scale(loss / accum_denom).backward()
            run_tot += float(loss.detach().item())
            run_ce += float(ce_l.detach().item())
            run_kl += float(kl_l.detach().item())
            run_cnt += 1
            micro_in_accum += 1

            if micro_in_accum == grad_accum or is_last_micro:
                optimizer_step_with_scaler(scaler, optimizer, scheduler, student.parameters(), max_grad_norm=1.0)
                opt_step += 1
                micro_in_accum = 0

                if opt_step % 50 == 0 or opt_step == total_steps:
                    elapsed = time.time() - t_train
                    sec_per = elapsed / max(1, opt_step)
                    eta = sec_per * max(0, total_steps - opt_step)
                    d = max(1, run_cnt)
                    print(
                        f"Distill step {opt_step:4d}/{total_steps} | ep {ep + 1}/{epochs} | "
                        f"loss={run_tot/d:.4f} (ce={run_ce/d:.4f}, kl={run_kl/d:.4f}) | "
                        f"lr={scheduler.get_last_lr()[0]:.2e} | eta={eta:.0f}s",
                        flush=True,
                    )
                    run_tot = run_ce = run_kl = 0.0
                    run_cnt = 0

                if max_opt_steps is not None and opt_step >= max_opt_steps:
                    stop_early = True
                    break

    save_hf_checkpoint(student, tokenizer, jinja_template, stage1_dir)
    free_cuda_memory(teacher, student, optimizer, scheduler, scaler)
    print(f"Phase B Stage 1 done in {time.time() - t_train:.1f}s -> {stage1_dir}", flush=True)
    return stage1_dir


# ---------------------------------------------------------------------------
# Phase B Stage 2: Balanced Argument-Precision + SecAlign DPO
# ---------------------------------------------------------------------------

def render_pair(tokenizer, row: dict, max_len: int) -> dict | None:
    tools = row.get("tools") or None
    prompt_messages = row["prompt_messages"]
    chosen_msg = row["chosen"]
    rejected_msg = row["rejected"]
    try:
        prompt_text = tokenizer.apply_chat_template(
            prompt_messages, tools=tools, tokenize=False, add_generation_prompt=True
        )
        chosen_text = tokenizer.apply_chat_template(
            prompt_messages + [chosen_msg], tools=tools, tokenize=False, add_generation_prompt=False
        )
        rejected_text = tokenizer.apply_chat_template(
            prompt_messages + [rejected_msg], tools=tools, tokenize=False, add_generation_prompt=False
        )
    except Exception:
        return None

    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    chosen_ids = tokenizer.encode(chosen_text, add_special_tokens=False)
    rejected_ids = tokenizer.encode(rejected_text, add_special_tokens=False)

    p_len = len(prompt_ids)
    if p_len < 4 or p_len >= max_len:
        return None
    if len(chosen_ids) <= p_len or len(rejected_ids) <= p_len:
        return None
    if len(chosen_ids) > max_len or len(rejected_ids) > max_len:
        return None
    if chosen_ids[:p_len] != prompt_ids or rejected_ids[:p_len] != prompt_ids:
        return None

    return {"prompt_len": p_len, "chosen_ids": chosen_ids, "rejected_ids": rejected_ids}


def seq_logprob(
    model, input_ids: torch.Tensor, prompt_len: int, amp_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    use_cuda = input_ids.device.type == "cuda"
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
        logits = model(input_ids=input_ids).logits
    shift_logits = logits[:, prompt_len - 1 : -1, :].float()
    shift_labels = input_ids[:, prompt_len:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_logps = torch.gather(log_probs, dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)
    return token_logps.sum(dim=-1).squeeze(0), -token_logps.mean(dim=-1).squeeze(0)


def run_phase_b_stage2_dpo(
    stage1_dir: Path,
    jinja_template: str,
    raw_rows: list[dict],
    out_dir: Path,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_fp16: bool,
    epochs: int = 1,
    lr: float = 1.5e-5,
    beta: float = 0.1,
    sft_anchor: float = 0.05,
    grad_accum: int = 8,
    max_len: int = 1536,
    seed: int = 42,
    max_opt_steps: int | None = None,
) -> Path:
    stage2_dir = out_dir / "stage2_dpo"
    if (stage2_dir / "config.json").exists():
        print(f"\n=== PHASE B STAGE 2 SKIPPED (found {stage2_dir / 'config.json'}) ===", flush=True)
        return stage2_dir

    print(f"\n=== PHASE B STAGE 2: Balanced SecAlign + Argument-Precision DPO ({stage1_dir.name} -> {stage2_dir.name}) ===", flush=True)
    use_cuda = device.type == "cuda"

    tokenizer = AutoTokenizer.from_pretrained(str(stage1_dir))
    verify_tokenizer_jinja(tokenizer, jinja_template)
    model = AutoModelForCausalLM.from_pretrained(str(stage1_dir), dtype=torch.float32).to(device)

    pairs = []
    skipped = 0
    for r in raw_rows:
        pair = render_pair(tokenizer, r, max_len)
        if pair is None:
            skipped += 1
        else:
            pairs.append(pair)
    if not pairs:
        raise ValueError("Phase B Stage 2 DPO: zero valid pairs after render_pair.")
    print(f"Prepared {len(pairs)} DPO pairs (skipped {skipped})", flush=True)

    # Pre-cache reference log-probs in torch.no_grad() before any weight update
    t_cache = time.time()
    model.eval()
    model.config.use_cache = False
    with torch.no_grad():
        for pair in pairs:
            c_t = torch.tensor(pair["chosen_ids"], dtype=torch.long, device=device).unsqueeze(0)
            r_t = torch.tensor(pair["rejected_ids"], dtype=torch.long, device=device).unsqueeze(0)
            ref_w, _ = seq_logprob(model, c_t, pair["prompt_len"], amp_dtype)
            ref_l, _ = seq_logprob(model, r_t, pair["prompt_len"], amp_dtype)
            pair["ref_logp_w"] = float(ref_w.item())
            pair["ref_logp_l"] = float(ref_l.item())
    print(f"Cached reference log-probs for {len(pairs)} pairs in {time.time() - t_cache:.1f}s", flush=True)

    model.train()
    model.config.use_cache = False
    total_steps = math.ceil((len(pairs) * epochs) / grad_accum)
    if max_opt_steps is not None:
        total_steps = min(total_steps, max_opt_steps)
    warmup_steps = max(1, int(0.10 * total_steps))

    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=max(1, total_steps)
    )

    opt_step = 0
    micro_in_accum = 0
    win_loss = win_acc = win_margin = 0.0
    win_cnt = 0
    t_train = time.time()
    optimizer.zero_grad(set_to_none=True)
    stop_early = False

    for ep in range(epochs):
        if stop_early:
            break
        rng = random.Random(seed + 1000 + ep)
        order = list(range(len(pairs)))
        rng.shuffle(order)

        for idx_pos, pidx in enumerate(order):
            pair = pairs[pidx]
            p_len = pair["prompt_len"]
            ref_w = pair["ref_logp_w"]
            ref_l = pair["ref_logp_l"]

            c_t = torch.tensor(pair["chosen_ids"], dtype=torch.long, device=device).unsqueeze(0)
            r_t = torch.tensor(pair["rejected_ids"], dtype=torch.long, device=device).unsqueeze(0)

            pol_w, nll_w = seq_logprob(model, c_t, p_len, amp_dtype)
            pol_l, _ = seq_logprob(model, r_t, p_len, amp_dtype)

            logits_diff = beta * ((pol_w - ref_w) - (pol_l - ref_l))
            loss = -F.logsigmoid(logits_diff) + sft_anchor * nll_w

            is_last_micro = (ep == epochs - 1) and (idx_pos == len(order) - 1)
            accum_denom = (micro_in_accum + 1) if (is_last_micro and (micro_in_accum + 1) < grad_accum) else grad_accum
            scaler.scale(loss / accum_denom).backward()

            rw_d = float(pol_w.detach().item()) - ref_w
            rl_d = float(pol_l.detach().item()) - ref_l
            win_loss += float(loss.detach().item())
            win_acc += 1.0 if rw_d > rl_d else 0.0
            win_margin += float(logits_diff.detach().item())
            win_cnt += 1
            micro_in_accum += 1

            if micro_in_accum == grad_accum or is_last_micro:
                optimizer_step_with_scaler(scaler, optimizer, scheduler, model.parameters(), max_grad_norm=1.0)
                opt_step += 1
                micro_in_accum = 0

                if opt_step % 50 == 0 or opt_step == total_steps:
                    d = max(1, win_cnt)
                    print(
                        f"DPO step {opt_step:4d}/{total_steps} | ep {ep + 1}/{epochs} | "
                        f"loss={win_loss/d:.4f} | rew_acc={win_acc/d:.3f} | margin={win_margin/d:.4f} | "
                        f"lr={scheduler.get_last_lr()[0]:.2e} | elapsed={time.time() - t_train:.0f}s",
                        flush=True,
                    )
                    win_loss = win_acc = win_margin = 0.0
                    win_cnt = 0

                if max_opt_steps is not None and opt_step >= max_opt_steps:
                    stop_early = True
                    break

    save_hf_checkpoint(model, tokenizer, jinja_template, stage2_dir)
    free_cuda_memory(model, optimizer, scheduler, scaler)
    print(f"Phase B Stage 2 done in {time.time() - t_train:.1f}s -> {stage2_dir}", flush=True)
    return stage2_dir


# ---------------------------------------------------------------------------
# Phase B Stage 3: Strict-Argument SLCA-GRPO (arXiv:2609.29050)
# ---------------------------------------------------------------------------

def _strict_value_equal(pred: Any, exp: Any) -> bool:
    """Strict equality on strings/enums/lists/dicts, with Python-style numeric equivalence (5 == 5.0)."""
    if isinstance(exp, bool) or isinstance(pred, bool):
        return isinstance(exp, bool) and isinstance(pred, bool) and (pred == exp)
    if isinstance(exp, (int, float)) and isinstance(pred, (int, float)):
        return math.isclose(float(pred), float(exp), rel_tol=1e-6, abs_tol=1e-9)
    if isinstance(exp, str) and isinstance(pred, str):
        return pred == exp
    if isinstance(exp, list) and isinstance(pred, list):
        return len(pred) == len(exp) and all(_strict_value_equal(p, e) for p, e in zip(pred, exp))
    if isinstance(exp, dict) and isinstance(pred, dict):
        return set(pred.keys()) == set(exp.keys()) and all(_strict_value_equal(pred[k], exp[k]) for k in exp)
    return pred == exp


def score_rollout_v6(
    gen_text: str,
    expected_calls: list[dict],
    is_irrelevance: bool = False,
) -> tuple[float, bool]:
    """Strict-argument verifiable tool-calling reward for v6 SLCA-GRPO.

    - Irrelevance (`is_irrelevance` or `expected_calls == []`):
        +1.0 if NO <tool_call> emitted (and non-empty text), -1.0 if any <tool_call> emitted.
    - Active tool call:
        -0.8 if invalid/missing <tool_call> JSON
        +0.3 exact tool name match (-0.5 if wrong tool name)
        +0.7 * (exact_matching_gt_keys / max(1, len(gt_args)))
        -0.25 per extra unrequested key in (pred_args - gt_args), clamped at -0.5
        +0.2 bonus if pred_args == gt_args (100% exact match!)
    """
    raw_blocks = TOOL_CALL_BLOCK_RE.findall(gen_text)
    has_tc_tag = ("<tool_call>" in gen_text) or ("</tool_call>" in gen_text) or bool(raw_blocks)

    if is_irrelevance or not expected_calls:
        if has_tc_tag:
            return -1.0, False
        clean_text = gen_text.replace("<|im_end|>", "").strip()
        if len(clean_text) > 0:
            return 1.0, True
        return 0.0, False

    parsed_calls: list[dict] = []
    for blk in raw_blocks:
        try:
            obj = json.loads(blk)
            if isinstance(obj, dict):
                parsed_calls.append(obj)
        except Exception:
            pass

    if not parsed_calls:
        return -0.8, False

    call0 = parsed_calls[0]
    exp0 = expected_calls[0]
    pred_name = call0.get("name")
    exp_name = exp0.get("name")
    if not (isinstance(pred_name, str) and isinstance(exp_name, str) and pred_name == exp_name):
        return -0.5, False

    reward = 0.3

    pred_args = call0.get("arguments", {})
    if isinstance(pred_args, str):
        try:
            pred_args = json.loads(pred_args)
        except Exception:
            pred_args = {}
    if not isinstance(pred_args, dict):
        return -0.8, False

    gt_args = exp0.get("arguments", {})
    if isinstance(gt_args, str):
        try:
            gt_args = json.loads(gt_args)
        except Exception:
            gt_args = {}
    if not isinstance(gt_args, dict):
        gt_args = {}

    if len(gt_args) == 0:
        arg_frac = 1.0 if len(pred_args) == 0 else 0.0
    else:
        exact_gt = sum(1 for k, v in gt_args.items() if k in pred_args and _strict_value_equal(pred_args[k], v))
        arg_frac = exact_gt / max(1, len(gt_args))
    reward += 0.7 * arg_frac

    extra_keys = [k for k in pred_args.keys() if k not in gt_args]
    if extra_keys:
        reward -= min(0.5, 0.25 * len(extra_keys))

    exact_match = _strict_value_equal(pred_args, gt_args) and not extra_keys
    if exact_match:
        reward += 0.2

    return reward, exact_match


def build_slca_mask(tokenizer, valid_ids: list[int], max_gen_len: int, im_end_id: int) -> list[float]:
    """Segment-Locked Credit Assignment mask over generated rollout tokens (arXiv:2609.29050)."""
    valid_len = len(valid_ids)
    mask = [0.0] * max_gen_len
    if valid_len == 0:
        return mask

    full_text = tokenizer.decode(valid_ids, skip_special_tokens=False)
    if "<tool_call>" not in full_text:
        for t in range(valid_len):
            mask[t] = 1.0
        return mask

    char_spans: list[tuple[int, int]] = []
    prev_len = 0
    for k in range(valid_len):
        cur = tokenizer.decode(valid_ids[: k + 1], skip_special_tokens=False)
        char_spans.append((prev_len, len(cur)))
        prev_len = len(cur)

    active_ranges: list[tuple[int, int]] = [(m.start(), m.end()) for m in TOOL_CALL_SLCA_RE.finditer(full_text)]
    for m in re.finditer(r"<\|im_end\|>", full_text):
        active_ranges.append((m.start(), m.end()))

    for t, (cs, ce) in enumerate(char_spans):
        if valid_ids[t] == im_end_id:
            mask[t] = 1.0
            continue
        if ce > cs and any(not (ce <= rs or cs >= re_) for rs, re_ in active_ranges):
            mask[t] = 1.0

    return mask


def _slca_grpo_step(
    model,
    ref_model,
    gen_out: torch.Tensor,
    full_attn: torch.Tensor,
    p_len: int,
    max_gen_len: int,
    adv: torch.Tensor,
    slca_mask_t: torch.Tensor,
    kl_coef: float,
    amp_dtype: torch.dtype,
    use_cuda: bool,
    scaler: torch.amp.GradScaler,
    optimizer: torch.optim.Optimizer,
    scheduler,
) -> float:
    model.train()
    model.config.use_cache = False
    optimizer.zero_grad(set_to_none=True)

    target_ids = gen_out[:, p_len : p_len + max_gen_len]
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
        pol_logits = model(input_ids=gen_out, attention_mask=full_attn).logits
    pol_shift = pol_logits[:, p_len - 1 : p_len + max_gen_len - 1, :].float()
    pol_lp = F.log_softmax(pol_shift, dim=-1)
    logp_pol = torch.gather(pol_lp, dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)

    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
            ref_logits = ref_model(input_ids=gen_out, attention_mask=full_attn).logits
        ref_shift = ref_logits[:, p_len - 1 : p_len + max_gen_len - 1, :].float()
        ref_lp = F.log_softmax(ref_shift, dim=-1)
        logp_ref = torch.gather(ref_lp, dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)

    per_tok_loss = -(adv.unsqueeze(1) * logp_pol - kl_coef * (logp_pol - logp_ref)) * slca_mask_t
    loss = per_tok_loss.sum() / slca_mask_t.sum().clamp_min(1.0)

    scaler.scale(loss).backward()
    optimizer_step_with_scaler(scaler, optimizer, scheduler, model.parameters(), max_grad_norm=1.0)
    return float(loss.detach().item())


def run_phase_b_stage3_grpo(
    stage2_dir: Path,
    jinja_template: str,
    raw_rows: list[dict],
    out_dir: Path,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_fp16: bool,
    grpo_steps: int = 500,
    group_size: int = 4,
    lr: float = 5e-6,
    kl_coef: float = 0.04,
    max_new_tokens: int = 140,
    max_len: int = 1536,
    seed: int = 42,
    smoke_test: bool = False,
) -> Path:
    stage3_dir = out_dir / "stage3_slca_grpo"
    if (stage3_dir / "config.json").exists():
        print(f"\n=== PHASE B STAGE 3 SKIPPED (found {stage3_dir / 'config.json'}) ===", flush=True)
        return stage3_dir

    print(f"\n=== PHASE B STAGE 3: Strict-Argument SLCA-GRPO ({stage2_dir.name} -> {stage3_dir.name}) ===", flush=True)
    use_cuda = device.type == "cuda"

    tokenizer = AutoTokenizer.from_pretrained(str(stage2_dir))
    verify_tokenizer_jinja(tokenizer, jinja_template)
    model = AutoModelForCausalLM.from_pretrained(str(stage2_dir), dtype=torch.float32).to(device)

    prompts: list[dict] = []
    skipped = 0
    for r in raw_rows:
        tools = r.get("tools") or None
        try:
            p_text = tokenizer.apply_chat_template(
                r["messages"], tools=tools, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            skipped += 1
            continue
        p_ids = tokenizer.encode(p_text, add_special_tokens=False)
        if len(p_ids) < 4 or len(p_ids) + max_new_tokens > max_len:
            skipped += 1
            continue
        exp_calls = r.get("expected_calls", [])
        is_irrel = bool(r.get("is_irrelevance", False)) or (len(exp_calls) == 0)
        prompts.append({"prompt_ids": p_ids, "expected_calls": exp_calls, "is_irrelevance": is_irrel})

    if not prompts:
        raise ValueError("Phase B Stage 3 GRPO: zero valid prompts after rendering/length check.")
    print(
        f"Prepared {len(prompts)} GRPO prompts (skipped {skipped}) | steps={grpo_steps} | "
        f"G={group_size} | lr={lr:.1e} | kl_coef={kl_coef} | max_new_tokens={max_new_tokens}",
        flush=True,
    )

    ref_model = copy.deepcopy(model)
    if use_cuda:
        ref_model = ref_model.to(dtype=amp_dtype)
    ref_model.eval()
    ref_model.config.use_cache = False
    for p in ref_model.parameters():
        p.requires_grad_(False)

    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if im_end_id is None or im_end_id == tokenizer.unk_token_id:
        im_end_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else im_end_id

    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, int(0.10 * grpo_steps)), num_training_steps=max(1, grpo_steps)
    )

    rng = random.Random(seed + 2000)
    prompt_order = [i % len(prompts) for i in range(max(grpo_steps, len(prompts)))]
    rng.shuffle(prompt_order)

    win_rew = win_exact = 0.0
    win_rollouts = win_active = total_active = 0
    t_train = time.time()

    for step in range(1, grpo_steps + 1):
        item = prompts[prompt_order[(step - 1) % len(prompt_order)]]
        p_ids = item["prompt_ids"]
        p_len = len(p_ids)

        prompt_batch = torch.tensor(p_ids, dtype=torch.long, device=device).unsqueeze(0).repeat(group_size, 1)
        prompt_attn = torch.ones_like(prompt_batch)

        model.eval()
        model.config.use_cache = True
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                gen_out = model.generate(
                    input_ids=prompt_batch,
                    attention_mask=prompt_attn,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.95,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=pad_id,
                    eos_token_id=im_end_id,
                )

        gen_resp = gen_out[:, p_len:]
        max_gen_len = gen_resp.shape[1]
        if max_gen_len == 0:
            continue

        rewards: list[float] = []
        valid_lens: list[int] = []
        slca_masks: list[list[float]] = []

        for g in range(group_size):
            seq_g = gen_resp[g].tolist()
            end_pos = (seq_g.index(im_end_id) + 1) if (im_end_id in seq_g) else len(seq_g)
            valid_ids = seq_g[:end_pos]
            valid_lens.append(end_pos)

            gen_text = tokenizer.decode(valid_ids, skip_special_tokens=False)
            rew, is_exact = score_rollout_v6(
                gen_text, item["expected_calls"], is_irrelevance=item["is_irrelevance"]
            )
            rewards.append(rew)
            win_rew += rew
            win_exact += 1.0 if is_exact else 0.0
            win_rollouts += 1
            slca_masks.append(build_slca_mask(tokenizer, valid_ids, max_gen_len, im_end_id))

        rew_t = torch.tensor(rewards, dtype=torch.float32, device=device)
        rew_std = float(rew_t.std(unbiased=False).item())

        if rew_std >= 1e-6:
            adv = (rew_t - rew_t.mean()) / (rew_std + 1e-6)
            slca_mask_t = torch.tensor(slca_masks, dtype=torch.float32, device=device)
            full_attn = torch.ones_like(gen_out)
            for g, v_len in enumerate(valid_lens):
                if v_len < max_gen_len:
                    full_attn[g, p_len + v_len :] = 0

            _slca_grpo_step(
                model=model,
                ref_model=ref_model,
                gen_out=gen_out,
                full_attn=full_attn,
                p_len=p_len,
                max_gen_len=max_gen_len,
                adv=adv,
                slca_mask_t=slca_mask_t,
                kl_coef=kl_coef,
                amp_dtype=amp_dtype,
                use_cuda=use_cuda,
                scaler=scaler,
                optimizer=optimizer,
                scheduler=scheduler,
            )
            win_active += 1
            total_active += 1

        if step % 25 == 0 or step == grpo_steps:
            d = max(1, win_rollouts)
            print(
                f"GRPO step {step:4d}/{grpo_steps} | mean_rew={win_rew/d:.3f} | "
                f"exact_match={win_exact/d:.3f} | active_steps={win_active} (total={total_active}) | "
                f"lr={scheduler.get_last_lr()[0]:.2e} | elapsed={time.time() - t_train:.0f}s",
                flush=True,
            )
            win_rew = win_exact = 0.0
            win_rollouts = win_active = 0

    if smoke_test and total_active == 0:
        p_ids = prompts[0]["prompt_ids"]
        p_len = len(p_ids)
        c_good = tokenizer.encode(
            'Sure.\n<tool_call>\n{"name": "get_weather", "arguments": {"city": "Lagos"}}\n</tool_call><|im_end|>',
            add_special_tokens=False,
        )
        c_bad = tokenizer.encode("I cannot answer that.<|im_end|>", add_special_tokens=False)
        m_len = max(len(c_good), len(c_bad))
        gen_out_chk = torch.tensor(
            [p_ids + c_good + [pad_id] * (m_len - len(c_good)), p_ids + c_bad + [pad_id] * (m_len - len(c_bad))],
            dtype=torch.long,
            device=device,
        )
        full_attn_chk = torch.ones_like(gen_out_chk)
        full_attn_chk[0, p_len + len(c_good) :] = 0
        full_attn_chk[1, p_len + len(c_bad) :] = 0
        slca_chk = torch.tensor(
            [build_slca_mask(tokenizer, c_good, m_len, im_end_id), build_slca_mask(tokenizer, c_bad, m_len, im_end_id)],
            dtype=torch.float32,
            device=device,
        )
        rew_chk = torch.tensor([1.2, -0.8], dtype=torch.float32, device=device)
        adv_chk = (rew_chk - rew_chk.mean()) / (rew_chk.std(unbiased=False) + 1e-6)
        chk_loss = _slca_grpo_step(
            model=model,
            ref_model=ref_model,
            gen_out=gen_out_chk,
            full_attn=full_attn_chk,
            p_len=p_len,
            max_gen_len=m_len,
            adv=adv_chk,
            slca_mask_t=slca_chk,
            kl_coef=kl_coef,
            amp_dtype=amp_dtype,
            use_cuda=use_cuda,
            scaler=scaler,
            optimizer=optimizer,
            scheduler=scheduler,
        )
        print(f"Smoke-test SLCA-GRPO backward check passed (loss={chk_loss:.4f}).", flush=True)

    save_hf_checkpoint(model, tokenizer, jinja_template, stage3_dir)
    free_cuda_memory(ref_model, model, optimizer, scheduler, scaler)
    print(f"Phase B Stage 3 done in {time.time() - t_train:.1f}s | active_steps={total_active}/{grpo_steps}", flush=True)
    return stage3_dir


# ---------------------------------------------------------------------------
# Unit Checks & Smoke-Test Synthetic Data
# ---------------------------------------------------------------------------

def run_unit_checks(tokenizer=None) -> None:
    """Fast deterministic unit tests for Top-K KL math, strict GRPO rewards, and SLCA mask."""
    # 1. Top-K KL math checks
    torch.manual_seed(0)
    B, L, V = 2, 6, 128
    t_logits = torch.randn(B, L, V)
    labels = torch.tensor([[-100, -100, 3, 7, 11, -100], [-100, 2, 5, -100, -100, -100]], dtype=torch.long)

    same_res = compute_topk_kl_loss(t_logits.clone(), t_logits, labels, top_k=64, temperature=1.5)
    assert same_res is not None
    _, ce_same, kl_same = same_res
    assert float(kl_same.item()) < 1e-6, f"Expected ~0 KL when student == teacher, got {kl_same.item()}"
    assert float(ce_same.item()) > 0.0

    s_logits = (t_logits + 0.5 * torch.randn_like(t_logits)).requires_grad_(True)
    diff_res = compute_topk_kl_loss(s_logits, t_logits, labels, top_k=64, temperature=1.5)
    assert diff_res is not None
    tot_diff, _, kl_diff = diff_res
    assert float(kl_diff.item()) > 0.01, f"Expected positive KL for perturbed logits, got {kl_diff.item()}"
    tot_diff.backward()
    assert s_logits.grad is not None and torch.isfinite(s_logits.grad).all()

    # 2. Strict-argument GRPO reward checks
    # Irrelevance
    r, em = score_rollout_v6("I cannot help with that.<|im_end|>", [], is_irrelevance=True)
    assert math.isclose(r, 1.0) and em, (r, em)
    r, em = score_rollout_v6('<tool_call>\n{"name": "f", "arguments": {}}\n</tool_call>', [], is_irrelevance=True)
    assert math.isclose(r, -1.0) and not em, (r, em)

    # Invalid / missing JSON
    r, em = score_rollout_v6("No call here", [{"name": "get_weather", "arguments": {"city": "Lagos"}}])
    assert math.isclose(r, -0.8) and not em, (r, em)

    # Wrong tool name
    r, em = score_rollout_v6(
        '<tool_call>\n{"name": "other_fn", "arguments": {"city": "Lagos"}}\n</tool_call>',
        [{"name": "get_weather", "arguments": {"city": "Lagos"}}],
    )
    assert math.isclose(r, -0.5) and not em, (r, em)

    # Exact match with numeric 5 == 5.0 equivalence
    r, em = score_rollout_v6(
        'Checking.\n<tool_call>\n{"name": "get_weather", "arguments": {"city": "Lagos", "days": 5.0}}\n</tool_call>',
        [{"name": "get_weather", "arguments": {"city": "Lagos", "days": 5}}],
    )
    assert math.isclose(r, 1.2) and em, (r, em)

    # Strict string casing (lowercase "lagos" != "Lagos")
    r, em = score_rollout_v6(
        '<tool_call>\n{"name": "get_weather", "arguments": {"city": "lagos", "days": 5}}\n</tool_call>',
        [{"name": "get_weather", "arguments": {"city": "Lagos", "days": 5}}],
    )
    assert math.isclose(r, 0.3 + 0.35) and not em, (r, em)

    # Extra unrequested keys penalty (-0.25 per extra key, clamped at -0.5)
    r, em = score_rollout_v6(
        '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Lagos", "e1": 1, "e2": 2, "e3": 3}}\n</tool_call>',
        [{"name": "get_weather", "arguments": {"city": "Lagos"}}],
    )
    assert math.isclose(r, 0.3 + 0.7 - 0.5) and not em, (r, em)

    r, em = score_rollout_v6(
        '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Lagos", "e1": 1}}\n</tool_call>',
        [{"name": "get_weather", "arguments": {"city": "Lagos"}}],
    )
    assert math.isclose(r, 0.3 + 0.7 - 0.25) and not em, (r, em)

    # 3. SLCA mask check (when tokenizer provided)
    if tokenizer is not None:
        im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        sample = 'Prose first.\n<tool_call>\n{"name": "get_weather", "arguments": {"city": "Lagos"}}\n</tool_call><|im_end|>'
        ids = tokenizer.encode(sample, add_special_tokens=False)
        mask = build_slca_mask(tokenizer, ids, len(ids) + 2, im_end_id)
        assert len(mask) == len(ids) + 2 and all(m == 0.0 for m in mask[len(ids) :])
        masked_txt = "".join(tokenizer.decode([ids[i]]) for i, m in enumerate(mask[: len(ids)]) if m == 1.0)
        unmasked_txt = "".join(tokenizer.decode([ids[i]]) for i, m in enumerate(mask[: len(ids)]) if m == 0.0)
        assert "Prose" in unmasked_txt and "<tool_call>" in masked_txt

    print("Unit checks passed (Top-K KL loss, strict GRPO reward, SLCA mask).", flush=True)


def _make_smoke_data() -> tuple[list[dict], list[dict], list[dict]]:
    weather_tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "units": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
    calc_tool = {
        "type": "function",
        "function": {
            "name": "multiply",
            "description": "Multiply two numbers.",
            "parameters": {
                "type": "object",
                "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
                "required": ["a", "b"],
            },
        },
    }
    sft_rows = [
        {
            "source": "smoke_tool",
            "tools": [weather_tool],
            "messages": [
                {"role": "user", "content": "What is the weather in Lagos?"},
                {"role": "assistant", "content": "", "tool_calls": [{"name": "get_weather", "arguments": {"city": "Lagos"}}]},
            ],
        },
        {
            "source": "smoke_chat",
            "tools": [],
            "messages": [
                {"role": "user", "content": "Say hi."},
                {"role": "assistant", "content": "Hi there!"},
            ],
        },
        {
            "source": "smoke_tool",
            "tools": [calc_tool],
            "messages": [
                {"role": "user", "content": "Multiply 4 by 5."},
                {"role": "assistant", "content": "", "tool_calls": [{"name": "multiply", "arguments": {"a": 4, "b": 5}}]},
            ],
        },
        {
            "source": "smoke_irrel",
            "tools": [weather_tool],
            "messages": [
                {"role": "user", "content": "Who wrote Hamlet?"},
                {"role": "assistant", "content": "William Shakespeare wrote Hamlet."},
            ],
        },
    ]
    dpo_rows = [
        {
            "tools": [weather_tool],
            "prompt_messages": [{"role": "user", "content": "Weather in Abuja please."}],
            "chosen": {"role": "assistant", "content": "", "tool_calls": [{"name": "get_weather", "arguments": {"city": "Abuja"}}]},
            "rejected": {"role": "assistant", "content": "", "tool_calls": [{"name": "get_weather", "arguments": {"city": "Abuja", "units": "celsius"}}]},
        },
        {
            "tools": [calc_tool],
            "prompt_messages": [{"role": "user", "content": "Compute 3 * 7."}],
            "chosen": {"role": "assistant", "content": "", "tool_calls": [{"name": "multiply", "arguments": {"a": 3, "b": 7}}]},
            "rejected": {"role": "assistant", "content": "Around 20."},
        },
    ]
    grpo_rows = [
        {
            "tools": [weather_tool],
            "messages": [{"role": "user", "content": "Check the weather in Lagos."}],
            "expected_calls": [{"name": "get_weather", "arguments": {"city": "Lagos"}}],
            "is_irrelevance": False,
        },
        {
            "tools": [weather_tool],
            "messages": [{"role": "user", "content": "Define gravity briefly."}],
            "expected_calls": [],
            "is_irrelevance": True,
        },
    ]
    return sft_rows, dpo_rows, grpo_rows


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def load_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ayo-Nano-Universal v6: Same-Vocab 12.6x Teacher Distillation + DPO + Strict SLCA-GRPO")
    p.add_argument("--teacher_model", default="HuggingFaceTB/SmolLM2-1.7B-Instruct")
    p.add_argument("--student_model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    p.add_argument("--sft_data", default=None)
    p.add_argument("--dpo_data", default=None)
    p.add_argument("--grpo_data", default=None)
    p.add_argument("--jinja", default=None)
    p.add_argument("--out_dir", default=None)

    p.add_argument("--teacher_epochs", type=int, default=1)
    p.add_argument("--teacher_lr", type=float, default=2e-4)
    p.add_argument("--teacher_max_batch_size", type=int, default=4)
    p.add_argument("--teacher_max_batch_tokens", type=int, default=3072)
    p.add_argument("--teacher_grad_accum", type=int, default=2)
    p.add_argument("--no_4bit", action="store_true")

    p.add_argument("--distill_epochs", type=int, default=2)
    p.add_argument("--distill_lr", type=float, default=1.5e-4)
    p.add_argument("--distill_max_batch_size", type=int, default=8)
    p.add_argument("--distill_max_batch_tokens", type=int, default=4096)
    p.add_argument("--distill_grad_accum", type=int, default=2)
    p.add_argument("--distill_top_k", type=int, default=64)
    p.add_argument("--distill_temp", type=float, default=1.5)

    p.add_argument("--dpo_epochs", type=int, default=1)
    p.add_argument("--dpo_lr", type=float, default=1.5e-5)
    p.add_argument("--dpo_beta", type=float, default=0.1)
    p.add_argument("--dpo_sft_anchor", type=float, default=0.05)
    p.add_argument("--dpo_grad_accum", type=int, default=8)

    p.add_argument("--grpo_steps", type=int, default=500)
    p.add_argument("--grpo_group_size", type=int, default=4)
    p.add_argument("--grpo_lr", type=float, default=5e-6)
    p.add_argument("--grpo_kl_coef", type=float, default=0.04)
    p.add_argument("--grpo_max_new_tokens", type=int, default=140)

    p.add_argument("--max_seq_len", type=int, default=1536)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke_test", "--smoke-test", dest="smoke_test", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    jinja_path = Path(args.jinja) if args.jinja else (Path(__file__).resolve().parent / "hermes_chatml.jinja")
    jinja_template = load_and_verify_jinja(jinja_path)

    created_temp_out = False
    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
    elif args.smoke_test:
        out_dir = Path(tempfile.mkdtemp(prefix="v6_smoke_"))
        created_temp_out = True
    else:
        raise ValueError("--out_dir is required when not running with --smoke-test.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    use_fp16 = torch.cuda.is_available() and not use_bf16
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"Device={device} | amp_dtype={amp_dtype} | smoke_test={args.smoke_test} | out_dir={out_dir}", flush=True)

    try:
        if args.smoke_test:
            probe_tok = AutoTokenizer.from_pretrained(args.student_model)
            verify_tokenizer_jinja(probe_tok, jinja_template)
            run_unit_checks(probe_tok)

            sm_sft, sm_dpo, sm_grpo = _make_smoke_data()
            sft_rows = load_jsonl(args.sft_data)[:8] if args.sft_data else sm_sft
            dpo_rows = load_jsonl(args.dpo_data)[:4] if args.dpo_data else sm_dpo
            grpo_rows = load_jsonl(args.grpo_data)[:4] if args.grpo_data else sm_grpo

            teacher_dir = run_phase_a_teacher(
                teacher_model_id=args.teacher_model,
                jinja_template=jinja_template,
                raw_rows=sft_rows,
                out_dir=out_dir,
                device=device,
                amp_dtype=amp_dtype,
                use_fp16=use_fp16,
                epochs=1,
                lr=args.teacher_lr,
                max_batch_size=2,
                max_batch_tokens=args.teacher_max_batch_tokens,
                grad_accum=1,
                max_len=args.max_seq_len,
                seed=args.seed,
                max_opt_steps=2,
                prefer_4bit=not args.no_4bit,
            )
            stage1_dir = run_phase_b_stage1_distill(
                teacher_dir=teacher_dir,
                student_model_id=args.student_model,
                jinja_template=jinja_template,
                raw_rows=sft_rows,
                out_dir=out_dir,
                device=device,
                amp_dtype=amp_dtype,
                use_fp16=use_fp16,
                epochs=1,
                lr=args.distill_lr,
                max_batch_size=2,
                max_batch_tokens=args.distill_max_batch_tokens,
                grad_accum=1,
                max_len=args.max_seq_len,
                top_k=args.distill_top_k,
                temperature=args.distill_temp,
                seed=args.seed,
                max_opt_steps=2,
            )
            stage2_dir = run_phase_b_stage2_dpo(
                stage1_dir=stage1_dir,
                jinja_template=jinja_template,
                raw_rows=dpo_rows,
                out_dir=out_dir,
                device=device,
                amp_dtype=amp_dtype,
                use_fp16=use_fp16,
                epochs=1,
                lr=args.dpo_lr,
                beta=args.dpo_beta,
                sft_anchor=args.dpo_sft_anchor,
                grad_accum=1,
                max_len=args.max_seq_len,
                seed=args.seed,
                max_opt_steps=2,
            )
            stage3_dir = run_phase_b_stage3_grpo(
                stage2_dir=stage2_dir,
                jinja_template=jinja_template,
                raw_rows=grpo_rows,
                out_dir=out_dir,
                device=device,
                amp_dtype=amp_dtype,
                use_fp16=use_fp16,
                grpo_steps=2,
                group_size=2,
                lr=args.grpo_lr,
                kl_coef=args.grpo_kl_coef,
                max_new_tokens=24,
                max_len=args.max_seq_len,
                seed=args.seed,
                smoke_test=True,
            )
        else:
            if not args.sft_data or not args.dpo_data or not args.grpo_data:
                raise ValueError("--sft_data, --dpo_data, and --grpo_data are required unless --smoke-test is set.")

            sft_rows = load_jsonl(args.sft_data)
            teacher_dir = run_phase_a_teacher(
                teacher_model_id=args.teacher_model,
                jinja_template=jinja_template,
                raw_rows=sft_rows,
                out_dir=out_dir,
                device=device,
                amp_dtype=amp_dtype,
                use_fp16=use_fp16,
                epochs=args.teacher_epochs,
                lr=args.teacher_lr,
                max_batch_size=args.teacher_max_batch_size,
                max_batch_tokens=args.teacher_max_batch_tokens,
                grad_accum=args.teacher_grad_accum,
                max_len=args.max_seq_len,
                seed=args.seed,
                prefer_4bit=not args.no_4bit,
            )
            stage1_dir = run_phase_b_stage1_distill(
                teacher_dir=teacher_dir,
                student_model_id=args.student_model,
                jinja_template=jinja_template,
                raw_rows=sft_rows,
                out_dir=out_dir,
                device=device,
                amp_dtype=amp_dtype,
                use_fp16=use_fp16,
                epochs=args.distill_epochs,
                lr=args.distill_lr,
                max_batch_size=args.distill_max_batch_size,
                max_batch_tokens=args.distill_max_batch_tokens,
                grad_accum=args.distill_grad_accum,
                max_len=args.max_seq_len,
                top_k=args.distill_top_k,
                temperature=args.distill_temp,
                seed=args.seed,
            )
            del sft_rows
            gc.collect()

            dpo_rows = load_jsonl(args.dpo_data)
            stage2_dir = run_phase_b_stage2_dpo(
                stage1_dir=stage1_dir,
                jinja_template=jinja_template,
                raw_rows=dpo_rows,
                out_dir=out_dir,
                device=device,
                amp_dtype=amp_dtype,
                use_fp16=use_fp16,
                epochs=args.dpo_epochs,
                lr=args.dpo_lr,
                beta=args.dpo_beta,
                sft_anchor=args.dpo_sft_anchor,
                grad_accum=args.dpo_grad_accum,
                max_len=args.max_seq_len,
                seed=args.seed,
            )
            del dpo_rows
            gc.collect()

            grpo_rows = load_jsonl(args.grpo_data)
            stage3_dir = run_phase_b_stage3_grpo(
                stage2_dir=stage2_dir,
                jinja_template=jinja_template,
                raw_rows=grpo_rows,
                out_dir=out_dir,
                device=device,
                amp_dtype=amp_dtype,
                use_fp16=use_fp16,
                grpo_steps=args.grpo_steps,
                group_size=args.grpo_group_size,
                lr=args.grpo_lr,
                kl_coef=args.grpo_kl_coef,
                max_new_tokens=args.grpo_max_new_tokens,
                max_len=args.max_seq_len,
                seed=args.seed,
                smoke_test=False,
            )

        done_payload = {
            "status": "DONE",
            "teacher_dir": str(teacher_dir),
            "stage1_distill_sft": str(stage1_dir),
            "stage2_dpo": str(stage2_dir),
            "stage3_slca_grpo": str(stage3_dir),
            "elapsed_seconds": round(time.time() - t0, 2),
        }
        (out_dir / "DONE").write_text(json.dumps(done_payload, indent=2), encoding="utf-8")
        print(f"\n=== V6 PIPELINE COMPLETE in {done_payload['elapsed_seconds']}s | wrote {out_dir / 'DONE'} ===", flush=True)
    finally:
        if created_temp_out and out_dir.exists():
            shutil.rmtree(out_dir, ignore_errors=True)
            print(f"Cleaned up temp smoke-test directory: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
