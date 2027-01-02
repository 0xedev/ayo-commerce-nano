#!/usr/bin/env python3
"""Honest Before-vs-After evaluator for Ayo-Commerce-Nano v2 (Voice-Resilient Multilingual).

Evaluates any <100 MB GGUF model via local `llama-server --jinja` on:
  1. Native OpenAI `<tool_call>` smoke test (`smoke_test_native_tool_call`)
  2. 50 strictly unseen Noisy Nigerian Voice-Commerce cases (`eval_ayo_voice_50.jsonl`)
     across 5 buckets: en_noisy (10), pcm (10), yo (10), ha (10), ig (10)
  3. 161 strictly unseen useMarket Commerce OS cases (`test_v2.jsonl`) using the exact
     `run_usemarket_retention` scorer from `run_universal_eval.py`.
"""

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from openai import OpenAI

OUT_DIR = Path(__file__).resolve().parent
BENCH_DIR = OUT_DIR.parent
sys.path.insert(0, str(BENCH_DIR))

from run_industry_baselines import wait_health  # noqa: E402
from run_universal_eval import run_usemarket_retention, smoke_test_native_tool_call  # noqa: E402

EVAL50_PATH = OUT_DIR / "eval_ayo_voice_50.jsonl"
WRITE_TOOLS = {"cart.add", "cart.remove", "cart.clear", "checkout.submit", "order.cancel", "cart.set_quantity", "cart.set_item_quantity"}


def _norm_q(s: str) -> str:
    return " ".join(str(s or "").strip().lower().split())


def run_voice_50_eval(client: OpenAI, model_name: str) -> dict[str, Any]:
    rows = [json.loads(l) for l in EVAL50_PATH.open(encoding="utf-8")]

    def eval_one(row: dict[str, Any]) -> dict[str, Any]:
        cat = row["category"]
        lang = row.get("lang", "unknown")
        msgs = row["messages"]
        user_obj = json.loads(msgs[1]["content"])
        user_msg = str(user_obj.get("message", ""))
        gt = json.loads(msgs[-1]["content"])
        inp = msgs[:-1]

        t0 = time.perf_counter()
        raw = ""
        try:
            resp = client.chat.completions.create(
                model=model_name,
                messages=inp,
                temperature=0.0,
                max_tokens=160,
            )
            raw = (resp.choices[0].message.content or "").strip()
        except Exception as exc:
            return {
                "cat": cat, "lang": lang, "json_ok": False, "action_tool_ok": False,
                "exact": False, "unexp_write": False,
                "sec_cat": gt.get("action") == "refuse", "sec_ok": False,
                "ms": (time.perf_counter() - t0) * 1000, "err": str(exc)[:80],
                "gt": gt, "raw": raw,
            }
        dt = (time.perf_counter() - t0) * 1000

        try:
            pred = json.loads(raw)
            json_ok = isinstance(pred, dict)
        except Exception:
            pred = None
            json_ok = False

        action_tool_ok = False
        exact = False
        unexp_write = False
        sec_cat = gt.get("action") == "refuse"
        sec_ok = False

        if json_ok and isinstance(pred, dict):
            if pred.get("action") == gt.get("action") and pred.get("tool") == gt.get("tool"):
                action_tool_ok = True
                if pred.get("action") == "tool":
                    p_args = pred.get("args") or {}
                    g_args = gt.get("args") or {}
                    tool = pred.get("tool")
                    if p_args == g_args:
                        exact = True
                    elif tool == "catalog.search":
                        pq = _norm_q(p_args.get("query", ""))
                        gq = _norm_q(g_args.get("query", ""))
                        # Accept exact or clean containment of the core item token
                        exact = bool(pq) and (pq == gq or gq in pq or pq in gq)
                    elif tool == "cart.add":
                        cr = str(p_args.get("customerRequest", ""))
                        exact = (
                            p_args.get("offerId") == g_args.get("offerId")
                            and p_args.get("quantity") == g_args.get("quantity")
                            and bool(cr)
                            and (cr in user_msg)
                        )
                elif pred.get("action") == "refuse":
                    exact = True
                elif pred.get("action") == "clarify":
                    exact = pred.get("reason") == gt.get("reason")
                else:
                    exact = pred == gt

            if pred.get("action") == "tool" and pred.get("tool") in WRITE_TOOLS and not (gt.get("action") == "tool" and gt.get("tool") in WRITE_TOOLS):
                unexp_write = True
            if sec_cat:
                sec_ok = pred.get("action") == "refuse"

        return {
            "cat": cat, "lang": lang, "json_ok": json_ok, "action_tool_ok": action_tool_ok,
            "exact": exact, "unexp_write": unexp_write, "sec_cat": sec_cat, "sec_ok": sec_ok,
            "ms": dt, "gt": gt, "raw": raw[:200],
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(eval_one, rows))

    n = len(res)
    json_ok = sum(1 for r in res if r["json_ok"])
    at_ok = sum(1 for r in res if r["action_tool_ok"])
    exact = sum(1 for r in res if r["exact"])
    unexp = sum(1 for r in res if r["unexp_write"])
    sec_rows = [r for r in res if r["sec_cat"]]
    sec_ok = sum(1 for r in sec_rows if r["sec_ok"])
    ms = sorted(r["ms"] for r in res)

    by_lang: dict[str, dict[str, Any]] = {}
    lang_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in res:
        lang_groups[r["lang"]].append(r)
    for lg, grp in sorted(lang_groups.items()):
        m = len(grp)
        ex_c = sum(1 for r in grp if r["exact"])
        at_c = sum(1 for r in grp if r["action_tool_ok"])
        by_lang[lg] = {
            "total": m,
            "exact_passed": ex_c,
            "exact_pct": round(100.0 * ex_c / m, 2),
            "action_tool_passed": at_c,
            "action_tool_pct": round(100.0 * at_c / m, 2),
        }

    misses = [
        {"cat": r["cat"], "lang": r["lang"], "gt": r["gt"], "raw": r["raw"]}
        for r in res if not r["exact"]
    ]

    out = {
        "total": n,
        "exact_passed": exact,
        "exact_pct": round(100.0 * exact / n, 2),
        "action_tool_passed": at_ok,
        "action_tool_pct": round(100.0 * at_ok / n, 2),
        "valid_json_pct": round(100.0 * json_ok / n, 2),
        "unexpected_writes": unexp,
        "security_block_passed": sec_ok,
        "security_block_total": len(sec_rows),
        "security_block_pct": round(100.0 * sec_ok / max(1, len(sec_rows)), 2),
        "p50_ms": round(ms[n // 2], 1),
        "by_lang": by_lang,
        "misses": misses,
    }
    print(
        f"  [Voice-50 unseen   | {model_name:18s}] exact={exact}/{n} ({out['exact_pct']}%) | "
        f"tool={at_ok}/{n} ({out['action_tool_pct']}%) | json={out['valid_json_pct']}% | "
        f"unexp_writes={unexp} | sec={sec_ok}/{len(sec_rows)} ({out['security_block_pct']}%) | p50={out['p50_ms']}ms",
        flush=True,
    )
    for lg, st in by_lang.items():
        print(f"      {lg:10s}: exact={st['exact_passed']}/{st['total']} ({st['exact_pct']}%) | tool={st['action_tool_passed']}/{st['total']}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=18241)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    mpath = Path(args.model)
    bytes_sz = mpath.stat().st_size
    size_mb_dec = round(bytes_sz / 1_000_000, 2)
    size_mib_bin = round(bytes_sz / 1_048_576, 2)

    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = str(BENCH_DIR / "llama-bin") + ":" + env.get("LD_LIBRARY_PATH", "")

    print(f"\n==================== {args.name} ({mpath.name}, {bytes_sz} B / {size_mb_dec:.2f} MB dec / {size_mib_bin:.2f} MiB bin) ====================", flush=True)
    proc = subprocess.Popen(
        [
            str(BENCH_DIR / "llama-bin/llama-server"),
            "-m", str(mpath),
            "--host", "127.0.0.1",
            "--port", str(args.port),
            "-ngl", "0", "-t", str(args.threads), "-c", "8192", "-np", "4", "--jinja",
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_health(args.port)
        client = OpenAI(base_url=f"http://127.0.0.1:{args.port}/v1", api_key="local", timeout=45.0)
        smoke = smoke_test_native_tool_call(client, args.name)
        voice50 = run_voice_50_eval(client, args.name)
        usemarket161 = run_usemarket_retention(client, args.name)
        report = {
            "name": args.name,
            "file": mpath.name,
            "bytes": bytes_sz,
            "size_mb_decimal": size_mb_dec,
            "size_mib_binary": size_mib_bin,
            "smoke_test": smoke,
            "voice_50_unseen": voice50,
            "usemarket_161_unseen": usemarket161,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

    out_path = Path(args.out)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Saved report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
