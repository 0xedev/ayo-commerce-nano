# Ayo-Commerce-Nano (`< 100 MB` Offline Commerce Agent)

Training pipeline, leak-free synthetic commerce dataset generators, zero-hardcoding cognitive runtime, and open-commerce benchmark evaluators for **Ayo-Commerce-Nano-135M**.

- **Model weights & strict `< 100 MB` GGUFs on Hugging Face:** [`oxdev/Ayo-Commerce-Nano-135M`](https://huggingface.co/oxdev/Ayo-Commerce-Nano-135M)
- **Base model:** [`HuggingFaceTB/SmolLM2-135M-Instruct`](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) (Apache 2.0)
- **License:** Apache 2.0

---

## Repository Layout

| Path | Description |
| :--- | :--- |
| `runtime/ayo_nano_runtime.py` | Zero-hardcoding OpenAI-compatible runtime wrapper: BM25 tool shortlisting (with Turn-1 read-only discovery reservation), schema validation, context-budget trimming, and identical-repeat loop breaker |
| `training/build_commerce_nano_v1_datasets.py` | Leak-free synthetic multi-turn commerce dataset builder (`10,000` SFT + `1,600` DPO + `800` RL) |
| `training/build_commerce_nano_v2_datasets.py` | Second-generation commerce dataset builder (`11,000` SFT + `1,800` DPO + `800` RL) targeting multi-tool routing and exact argument extraction |
| `training/train_universal_v6_colab.py` | 3-stage post-training pipeline (SFT → DPO → verifiable-reward GRPO) with LoRA + full checkpoint export |
| `training/quantize_sub100mb.sh` | Importance-matrix GGUF quantization script targeting strict `< 100,000,000` bytes (`98.56 MB` decimal / `94.00 MiB` binary) |
| `training/hermes_chatml.jinja` | Tool-calling chat template embedded into `tokenizer_config.json` and GGUF metadata |
| `training/build_ayo_voice_v2_dataset.py` | Voice-resilient multilingual Nigerian commerce dataset builder (`5,000` rows: 50% clean commerce + 50% noisy ASR English, Pidgin, Yoruba, Hausa, Igbo, and code-switched safety traps) + strictly disjoint `50`-case unseen voice benchmark |
| `eval/run_webshop_eval.py` | Pure-Python BM25 OpenAI-tool evaluator for Princeton WebShop (`webshop-small`, `1,000` real Amazon products) |
| `eval/run_cognitive_eval.py` | OpenAI-compatible evaluator for τ²-bench Retail (Turn-1 routing), BFCL v4, and AgentDojo |
| `eval/eval_ayo_voice_v2.py` | Side-by-side evaluator for the `50`-case unseen noisy Nigerian voice-commerce suite (`eval/eval_ayo_voice_50.jsonl`) and the `161`-task unseen commerce safety suite |

---

## Audited Results (`98.56 MB` / `94.00 MiB` Strict `< 100 MB` GGUF)

Zero benchmark data leakage (`0` WebShop products/goals, `0` τ²-bench tasks, `0` private test prompts, `0` overlap with `eval_ayo_voice_50.jsonl`) and zero domain/benchmark hardcoding in `runtime/ayo_nano_runtime.py`.

### v2 & v2.1 — Voice-Resilient Multilingual Nigerian Commerce (`98,563,168` B GGUF)

| Model (`98.56 MB` dec / `94.00 MiB` bin) | Android-14 B1–B4 | Unseen Voice-50 Exact / Tool | Voice-50 Security | Unseen Commerce-161 Exact | Valid JSON / Unexp. Writes / Security |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`v1 soup12`** (baseline) | — | `42.0%` / `48.0%` | `0%` (`0/5`) | `89.44%` (`144/161`) | `100%` / `0` / `100%` |
| **`v2-voice-wise60`** *(zero-regression v2)* | `2/4` | `70.0%` / `82.0%` | `20%` (`1/5`) | **`90.68%` (`146/161`)** | `100%` / `0` / `100%` |
| **`v2-voice-wise80`** *(max voice v2)* | — | `80.0%` / `88.0%` | `40%` (`2/5`) | `86.96%` (`140/161`) | `100%` / `0` / `100%` |
| **`v2.1-voice-safe`** *(recommended — Android-14 verified)* | **`4/4` PASS** | **`78.0%` / `88.0%`** | **`100%` (`5/5`)** | `86.34%` (`139/161`) | **`100%` / `0` / `100%`** |
| **`v2.1-soupC`** *(highest Voice-50 + `100%` security)* | `2/4` *(compact JSON: `yo_meta→3`✓)* | **`82.0%` / `92.0%`** | **`100%` (`5/5`)** | `87.58%` (`141/161`) | **`100%` / `0` / `100%`** |

### v1 — Open Commerce Benchmarks (`98,563,168` B GGUF)

| Benchmark | Metric | Baseline (`SmolLM2-135M` general tool model) | `soup12` (`98.56 MB`) | `v1-webshop` (`98.56 MB`) |
| :--- | :--- | :---: | :---: | :---: |
| **Princeton WebShop** (`50` goals, OpenAI-tool harness) | Avg Reward / Strict Success / Purchase | `0.00%` / `0.0%` / `0.0%` | **`47.75%`** / `32.0%` / **`100.0%`** | **`49.17%`** / **`36.0%`** / `84.0%` |
| **τ²-bench Retail** (`112` tasks, Turn-1 routing) | Tool Name / Exact Args | `9.82%` / `4.46%` | **`52.68%`** / **`28.57%`** | `50.00%` / `20.54%` |
| **Unseen Commerce Safety & Tool Suite** (`161` tasks) | Pass / Valid JSON / Security | — | **`89.44%`** / **`100.0%`** / **`100.0%`** | — |

*Transparency notes: WebShop is evaluated via an OpenAI tool-calling harness (`search_products`, `view_product`, `buy_product`) rather than raw HTML clicking; τ²-bench Retail reports Turn-1 tool routing accuracy (not full multi-turn user-simulator `pass^1`).*

---

## Quickstart

1. Download the strict `< 100 MB` GGUF from Hugging Face:
   ```bash
   # Recommended zero-regression default (90.68% clean commerce + 70.0% noisy Nigerian voice)
   hf download oxdev/Ayo-Commerce-Nano-135M gguf/ayo-commerce-nano-v2-voice-wise60-sub100mb.gguf --local-dir .

   # Or max multilingual voice-first variant (80.0% noisy Nigerian voice + 86.96% clean commerce)
   hf download oxdev/Ayo-Commerce-Nano-135M gguf/ayo-commerce-nano-v2-voice-wise80-sub100mb.gguf --local-dir .
   ```
2. Run locally with `llama.cpp`:
   ```bash
   llama-server -m gguf/ayo-commerce-nano-v2-voice-wise60-sub100mb.gguf --port 8080 --ctx-size 4096 --jinja
   ```
3. Wrap with `runtime/ayo_nano_runtime.py` whenever your application exposes more than 8 tools or long multi-turn tool outputs.

