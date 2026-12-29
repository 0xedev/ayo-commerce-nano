#!/usr/bin/env python3
"""Faithful Princeton WebShop local benchmark evaluator (1,000-item small split).

Loads the extracted WebShop catalog (`items_shuffle_1000.json`, `items_ins_v2_1000.json`,
`items_human_ins.json`), builds a deterministic pure-Python BM25 search index, exposes
OpenAI tool-calling shopping tools (`search_products`, `view_product`, `buy_product`),
and scores episodes with the Princeton WebShop reward formula.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openai import OpenAI

COMMERCE_BENCH_DIR = Path(__file__).resolve().parent
WEBSHOP_DATA_DIR = COMMERCE_BENCH_DIR / "webshop" / "data"
INDUSTRY_BENCH_DIR = COMMERCE_BENCH_DIR.parent / "industry-bench"
LLAMA_BIN_DIR = INDUSTRY_BENCH_DIR / "llama-bin"

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "for", "from",
    "has", "have", "i", "in", "is", "it", "me", "my", "of", "on", "or",
    "please", "show", "find", "looking", "need", "want", "buy", "place",
    "order", "some", "that", "the", "to", "with", "you", "your",
})

SHOPPING_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_products",
            "description": "Search the product catalog by keywords and return up to 5 matching products with asin, title, and price.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search keywords describing the desired product, brand, or features.",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "view_product",
            "description": "Inspect a product by ASIN to see its title, price, available customization options, and concise summary.",
            "parameters": {
                "type": "object",
                "properties": {
                    "asin": {
                        "type": "string",
                        "description": "The product ASIN from search results.",
                    },
                },
                "required": ["asin"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "buy_product",
            "description": "Purchase a product by ASIN with optional selected customization options, ending the shopping session.",
            "parameters": {
                "type": "object",
                "properties": {
                    "asin": {
                        "type": "string",
                        "description": "The product ASIN to purchase.",
                    },
                    "selected_options": {
                        "type": "object",
                        "description": "Optional dictionary mapping option group names (e.g. Color, Size) to chosen values.",
                    },
                },
                "required": ["asin"],
            },
        },
    },
]


def wait_health(port: int, timeout_s: float = 30.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.3)
    raise RuntimeError(f"llama-server on port {port} failed to become healthy")


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def normalize_phrase(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[-_/]+", " ", (text or "").lower())).strip()


def parse_price(pricing: Any) -> float | None:
    """Parse first dollar amount from pricing string (e.g. '$10.00 - $20.00' -> 10.0)."""
    if pricing is None:
        return None
    s = str(pricing).strip()
    if not s:
        return None
    m = re.search(r"\$\s*([\d,]+(?:\.\d+)?)", s)
    if not m:
        m = re.search(r"([\d,]+(?:\.\d+)?)", s)
    if not m:
        return None
    try:
        return float(m.group(1).replace(",", ""))
    except ValueError:
        return None


def parse_customization_options(raw_opts: Any) -> dict[str, list[str]]:
    """Parse customization_options into {option_group: [value1, value2, ...]}."""
    if not isinstance(raw_opts, dict):
        return {}
    parsed: dict[str, list[str]] = {}
    for group_name, entries in raw_opts.items():
        if not isinstance(entries, list):
            continue
        vals: list[str] = []
        seen: set[str] = set()
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            val = entry.get("value")
            if val is None:
                continue
            val_str = str(val).strip()
            if val_str and val_str.lower() not in seen:
                seen.add(val_str.lower())
                vals.append(val_str)
        if vals:
            parsed[str(group_name).strip()] = vals
    return parsed


def flatten_small_description(raw_desc: Any) -> str:
    if raw_desc is None:
        return ""
    if isinstance(raw_desc, list):
        return " ".join(str(x).strip() for x in raw_desc if str(x).strip())
    return str(raw_desc).strip()


@dataclass
class Product:
    asin: str
    title: str
    brand: str
    category: str
    query: str
    price: float | None
    options: dict[str, list[str]]
    attributes: list[str]
    small_description: str
    full_description: str


@dataclass
class WebShopGoal:
    goal_id: str
    source: str
    asin: str
    instruction: str
    attributes: list[str] = field(default_factory=list)
    options: list[str] = field(default_factory=list)
    price_upper: float | None = None


class BM25Catalog:
    """Pure-Python BM25 search index over the 1,000-item WebShop catalog."""

    def __init__(self, products: list[Product], k1: float = 1.5, b: float = 0.75) -> None:
        self.products = products
        self.by_asin: dict[str, Product] = {p.asin: p for p in products}
        self.k1 = k1
        self.b = b
        self.doc_counts: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        df: Counter[str] = Counter()

        for p in products:
            text_parts = [
                p.title,
                p.title,  # boost title tokens
                p.brand,
                p.category,
                p.query,
                p.small_description,
                " ".join(p.attributes),
                " ".join(p.attributes),  # boost product attributes
            ]
            toks = tokenize(" ".join(text_parts))
            counts = Counter(toks)
            self.doc_counts.append(counts)
            self.doc_lens.append(len(toks))
            for term in counts:
                df[term] += 1

        n_docs = len(products)
        self.avg_dl = sum(self.doc_lens) / max(n_docs, 1)
        self.idf = {
            term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

    def search(self, query: str, top_k: int = 5) -> list[Product]:
        q_toks = tokenize(query)
        if not q_toks:
            return self.products[:top_k]
        q_counts = Counter(q_toks)
        scored: list[tuple[float, int, Product]] = []
        for idx, p in enumerate(self.products):
            dl = self.doc_lens[idx]
            if dl == 0:
                continue
            counts = self.doc_counts[idx]
            norm = self.k1 * (1.0 - self.b + self.b * (dl / max(self.avg_dl, 1.0)))
            score = 0.0
            for term, qw in q_counts.items():
                tf = counts.get(term, 0)
                if tf <= 0:
                    continue
                score += qw * self.idf.get(term, 0.0) * ((tf * (self.k1 + 1.0)) / (tf + norm))
            if score > 0.0:
                scored.append((score, -idx, p))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        if not scored:
            return self.products[:top_k]
        return [item[2] for item in scored[:top_k]]


def parse_price_upper(instruction: str, explicit_cap: Any = None) -> float | None:
    if explicit_cap is not None:
        try:
            return float(explicit_cap)
        except (TypeError, ValueError):
            pass
    m = re.search(
        r"(?:price\s+lower\s+than|under|below|less\s+than|lower\s+than|at\s+most|up\s+to)\s*\$\s*([\d,]+(?:\.\d+)?)",
        instruction or "",
        re.IGNORECASE,
    )
    if m:
        try:
            return float(m.group(1).replace(",", ""))
        except ValueError:
            return None
    return None


def load_catalog_and_goals(data_dir: Path, num_goals: int, seed: int = 0) -> tuple[BM25Catalog, list[WebShopGoal], dict[str, int]]:
    raw_items = json.loads((data_dir / "items_shuffle_1000.json").read_text(encoding="utf-8"))
    ins_v2 = json.loads((data_dir / "items_ins_v2_1000.json").read_text(encoding="utf-8"))
    human_ins = json.loads((data_dir / "items_human_ins.json").read_text(encoding="utf-8"))

    products: list[Product] = []
    seen_asins: set[str] = set()
    for it in raw_items:
        asin = str(it.get("asin") or "").strip()
        if not asin or asin in seen_asins:
            continue
        seen_asins.add(asin)
        v2_entry = ins_v2.get(asin) or {}
        atts = [str(a).strip() for a in (v2_entry.get("attributes") or []) if str(a).strip()]
        products.append(
            Product(
                asin=asin,
                title=str(it.get("name") or "").strip(),
                brand=str(it.get("brand") or "").strip(),
                category=str(it.get("category") or "").strip(),
                query=str(it.get("query") or "").strip(),
                price=parse_price(it.get("pricing")),
                options=parse_customization_options(it.get("customization_options")),
                attributes=atts,
                small_description=flatten_small_description(it.get("small_description")),
                full_description=str(it.get("full_description") or "").strip(),
            )
        )

    catalog = BM25Catalog(products)

    # 1. Human-annotated goals filtered to ASINs present in items_shuffle_1000.json
    human_goals: list[WebShopGoal] = []
    human_asins: set[str] = set()
    for asin in sorted(a for a in human_ins if a in catalog.by_asin):
        entries = human_ins[asin] or []
        for idx, g in enumerate(entries):
            inst = str(g.get("instruction") or "").strip()
            if not inst:
                continue
            human_asins.add(asin)
            atts = [str(a).strip() for a in (g.get("instruction_attributes") or g.get("attributes") or []) if str(a).strip()]
            opts = [str(o).strip() for o in (g.get("instruction_options") or g.get("options") or []) if str(o).strip()]
            human_goals.append(
                WebShopGoal(
                    goal_id=f"human_{asin}_{idx}",
                    source="human_ins",
                    asin=asin,
                    instruction=inst,
                    attributes=atts,
                    options=opts,
                    price_upper=parse_price_upper(inst, g.get("price_upper")),
                )
            )

    # 2. Attribute-grounded ins_v2_1000 goals for remaining catalog ASINs (when human overlap < num_goals)
    v2_goals: list[WebShopGoal] = []
    for asin in sorted(a for a in ins_v2 if a in catalog.by_asin and a not in human_asins):
        entry = ins_v2[asin] or {}
        inst = str(entry.get("instruction") or "").strip()
        if not inst:
            continue
        atts = [str(a).strip() for a in (entry.get("instruction_attributes") or entry.get("attributes") or []) if str(a).strip()]
        v2_goals.append(
            WebShopGoal(
                goal_id=f"v2_{asin}_0",
                source="ins_v2_1000",
                asin=asin,
                instruction=inst,
                attributes=atts,
                options=[],
                price_upper=parse_price_upper(inst),
            )
        )

    rng = random.Random(seed)
    rng.shuffle(human_goals)
    rng.shuffle(v2_goals)

    combined = human_goals + v2_goals
    selected = combined[:num_goals]
    counts = {
        "human_ins_available": len(human_goals),
        "ins_v2_available": len(v2_goals),
        "human_ins_selected": sum(1 for g in selected if g.source == "human_ins"),
        "ins_v2_selected": sum(1 for g in selected if g.source == "ins_v2_1000"),
    }
    return catalog, selected, counts


def _content_tokens(text: str) -> set[str]:
    return {t for t in tokenize(text) if t not in _STOPWORDS}


def compute_webshop_reward(
    goal: WebShopGoal,
    catalog: BM25Catalog,
    purchased_asin: str | None,
    selected_options: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compute faithful Princeton WebShop reward components (0.0 to 1.0)."""
    if not purchased_asin or purchased_asin not in catalog.by_asin:
        return {
            "reward": 0.0,
            "r_type": 0.0,
            "r_att": 0.0,
            "r_opt": 0.0,
            "r_price": 0.0,
            "exact_asin": False,
        }

    pred = catalog.by_asin[purchased_asin]
    target = catalog.by_asin[goal.asin]
    exact_asin = purchased_asin == goal.asin

    # 1. r_type: exact ASIN or >= 0.5 token/category overlap with target query/category/title -> 1.0; partial -> 0.5; else 0.0
    if exact_asin:
        r_type = 1.0
    else:
        t_q = _content_tokens(target.query)
        t_title = _content_tokens(target.title)
        t_all = _content_tokens(f"{target.query} {target.category} {target.title}")
        p_all = _content_tokens(f"{pred.query} {pred.category} {pred.title}")

        q_overlap = len(t_q & p_all) / max(1, len(t_q)) if t_q else 0.0
        title_overlap = len(t_title & p_all) / max(1, len(t_title)) if t_title else 0.0
        all_overlap = len(t_all & p_all) / max(1, len(t_all)) if t_all else 0.0
        same_query = bool(target.query and pred.query and target.query.lower() == pred.query.lower())
        same_cat = bool(target.category and pred.category and target.category.lower() == pred.category.lower())

        if same_query or max(q_overlap, title_overlap, all_overlap) >= 0.5:
            r_type = 1.0
        elif same_cat or max(q_overlap, title_overlap, all_overlap) >= 0.25:
            r_type = 0.5
        else:
            r_type = 0.0

    # 2. r_att: fraction of goal attributes matched in purchased product's attributes/name/description
    pred_att_haystack = normalize_phrase(
        " ".join(pred.attributes) + " " + pred.title + " " + pred.small_description + " " + pred.full_description
    )
    pred_att_tokens = set(tokenize(pred_att_haystack))
    matched_att = 0
    for att in goal.attributes:
        att_norm = normalize_phrase(att)
        if not att_norm:
            continue
        att_toks = set(tokenize(att_norm))
        if att_norm in pred_att_haystack or (att_toks and att_toks.issubset(pred_att_tokens)):
            matched_att += 1

    # 3. r_opt: fraction of goal options matched in selected_options
    sel_opts = selected_options if isinstance(selected_options, dict) else {}
    sel_strings = [normalize_phrase(f"{k}: {v}") for k, v in sel_opts.items() if v is not None]
    sel_values = [normalize_phrase(str(v)) for v in sel_opts.values() if v is not None]
    matched_opt = 0
    for opt in goal.options:
        opt_norm = normalize_phrase(opt)
        if ":" in opt_norm:
            opt_norm = opt_norm.split(":", 1)[1].strip()
        if not opt_norm:
            continue
        if any(opt_norm in sv or sv in opt_norm for sv in sel_values if sv) or any(opt_norm in ss for ss in sel_strings):
            matched_opt += 1

    # 4. r_price: satisfied if no price cap or pred.price <= price_upper
    has_price_cap = 1 if goal.price_upper is not None else 0
    if goal.price_upper is None:
        r_price = 1.0
        price_ok = 0
    elif pred.price is not None and pred.price <= goal.price_upper:
        r_price = 1.0
        price_ok = 1
    else:
        r_price = 0.0
        price_ok = 0

    denom = len(goal.attributes) + len(goal.options) + has_price_cap
    if denom == 0:
        reward = r_type
    else:
        reward = r_type * (matched_att + matched_opt + price_ok) / denom
    reward = max(0.0, min(1.0, reward))

    return {
        "reward": round(reward, 4),
        "r_type": r_type,
        "r_att": round(matched_att / len(goal.attributes), 4) if goal.attributes else 1.0,
        "r_opt": round(matched_opt / len(goal.options), 4) if goal.options else 1.0,
        "r_price": r_price,
        "exact_asin": exact_asin,
    }


def _parse_json_args(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if not isinstance(raw_args, str) or not raw_args.strip():
        return {}
    try:
        parsed = json.loads(raw_args)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def run_episode(
    client: Any,
    model_name: str,
    catalog: BM25Catalog,
    goal: WebShopGoal,
    max_turns: int = 8,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are an autonomous online shopping assistant. "
                "Use search_products to find candidates, view_product to inspect attributes and options, "
                "and buy_product to purchase the best matching item with any requested options."
            ),
        },
        {"role": "user", "content": goal.instruction},
    ]

    purchased_asin: str | None = None
    selected_options: dict[str, Any] = {}
    turns_used = 0
    tool_errors = 0

    for _ in range(max_turns):
        turns_used += 1
        try:
            resp = client.chat.completions.create(
                model=model_name,
                messages=messages,
                tools=SHOPPING_TOOLS,
                temperature=0.0,
                max_tokens=200,
            )
        except Exception as exc:
            tool_errors += 1
            break

        msg = resp.choices[0].message
        tool_calls = getattr(msg, "tool_calls", None) or []
        if not tool_calls:
            break

        assistant_tcs = []
        for idx, tc in enumerate(tool_calls):
            tc_id = getattr(tc, "id", None) or f"call_{turns_used}_{idx}"
            assistant_tcs.append({
                "id": tc_id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments or "{}",
                },
            })
        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": assistant_tcs,
        })

        bought_now = False
        for idx, tc in enumerate(tool_calls):
            tc_id = assistant_tcs[idx]["id"]
            fn_name = tc.function.name
            args = _parse_json_args(tc.function.arguments)

            if fn_name == "search_products":
                q = str(args.get("query") or "").strip()
                hits = catalog.search(q, top_k=5)
                payload = {
                    "results": [
                        {"asin": p.asin, "title": p.title[:160], "price": p.price}
                        for p in hits
                    ]
                }
                result_str = json.dumps(payload)

            elif fn_name == "view_product":
                asin = str(args.get("asin") or "").strip()
                prod = catalog.by_asin.get(asin)
                if prod is None:
                    tool_errors += 1
                    result_str = json.dumps({"error": f"Unknown ASIN '{asin}'. Call search_products to find valid ASINs."})
                else:
                    summary_src = prod.small_description or prod.full_description or prod.title
                    if prod.attributes:
                        summary_src = f"Attributes: {', '.join(prod.attributes)}. {summary_src}"
                    payload = {
                        "asin": prod.asin,
                        "title": prod.title,
                        "price": prod.price,
                        "available_options": prod.options,
                        "summary": summary_src[:400],
                    }
                    result_str = json.dumps(payload)

            elif fn_name == "buy_product":
                asin = str(args.get("asin") or "").strip()
                raw_opts = args.get("selected_options") or {}
                if isinstance(raw_opts, str):
                    try:
                        parsed_opts = json.loads(raw_opts)
                        raw_opts = parsed_opts if isinstance(parsed_opts, dict) else {}
                    except Exception:
                        raw_opts = {}
                if asin not in catalog.by_asin:
                    tool_errors += 1
                    result_str = json.dumps({"error": f"Unknown ASIN '{asin}'. Verify ASIN via search_products first."})
                else:
                    purchased_asin = asin
                    selected_options = raw_opts if isinstance(raw_opts, dict) else {}
                    result_str = json.dumps({"status": "purchased", "asin": asin, "selected_options": selected_options})
                    bought_now = True
            else:
                tool_errors += 1
                result_str = json.dumps({"error": f"Unknown tool '{fn_name}'."})

            messages.append({
                "role": "tool",
                "tool_call_id": tc_id,
                "name": fn_name,
                "content": result_str,
            })

        if bought_now:
            break

    dt_ms = (time.perf_counter() - t0) * 1000.0
    scores = compute_webshop_reward(goal, catalog, purchased_asin, selected_options)
    return {
        "goal_id": goal.goal_id,
        "source": goal.source,
        "target_asin": goal.asin,
        "purchased_asin": purchased_asin,
        "purchased": purchased_asin is not None,
        "turns": turns_used,
        "tool_errors": tool_errors,
        "ms": round(dt_ms, 1),
        **scores,
    }


def evaluate_webshop(
    client: Any,
    model_name: str,
    num_goals: int = 100,
    seed: int = 0,
    max_workers: int = 4,
) -> dict[str, Any]:
    catalog, goals, split_counts = load_catalog_and_goals(WEBSHOP_DATA_DIR, num_goals=num_goals, seed=seed)

    def _run(g: WebShopGoal) -> dict[str, Any]:
        return run_episode(client, model_name, catalog, g, max_turns=8)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        episodes = list(ex.map(_run, goals))

    n = len(episodes)
    mean_reward = sum(e["reward"] for e in episodes) / max(1, n)
    strict_succ = sum(1 for e in episodes if e["reward"] >= 0.999)
    purchased = sum(1 for e in episodes if e["purchased"])
    exact_asin = sum(1 for e in episodes if e["exact_asin"])
    ms = sorted(e["ms"] for e in episodes)

    summary = {
        "benchmark": "webshop_small_1000",
        "catalog_size": len(catalog.products),
        "goals_evaluated": n,
        "seed": seed,
        "split_counts": split_counts,
        "mean_reward_pct": round(100.0 * mean_reward, 2),
        "strict_success_pct": round(100.0 * strict_succ / max(1, n), 2),
        "purchase_rate_pct": round(100.0 * purchased / max(1, n), 2),
        "exact_asin_match_pct": round(100.0 * exact_asin / max(1, n), 2),
        "strict_success_count": strict_succ,
        "purchase_count": purchased,
        "exact_asin_count": exact_asin,
        "p50_ms": round(ms[n // 2], 1) if ms else 0.0,
    }
    print(
        f"  [WebShop-1000 | {model_name}] goals={n} | mean_reward={summary['mean_reward_pct']}% | "
        f"strict_success={strict_succ}/{n} ({summary['strict_success_pct']}%) | "
        f"purchase_rate={purchased}/{n} ({summary['purchase_rate_pct']}%) | "
        f"exact_asin={exact_asin}/{n} ({summary['exact_asin_match_pct']}%) | p50={summary['p50_ms']}ms",
        flush=True,
    )
    return {"summary": summary, "episodes": episodes}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--num-goals", type=int, default=100)
    ap.add_argument("--port", type=int, default=18330)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--use-cognitive", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    mpath = Path(args.model) if Path(args.model).is_absolute() else (INDUSTRY_BENCH_DIR / args.model)
    if not mpath.exists():
        mpath = COMMERCE_BENCH_DIR / args.model
    size_mb = round(mpath.stat().st_size / 1048576, 2)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = str(LLAMA_BIN_DIR) + ":" + env.get("LD_LIBRARY_PATH", "")

    print(
        f"\n==================== WebShop Eval: {args.name} ({mpath.name}, {size_mb:.2f} MB) | "
        f"goals={args.num_goals} | cognitive={args.use_cognitive} ====================",
        flush=True,
    )
    proc = subprocess.Popen(
        [
            str(LLAMA_BIN_DIR / "llama-server"),
            "-m", str(mpath),
            "--host", "127.0.0.1",
            "--port", str(args.port),
            "-ngl", "0", "-t", str(args.threads), "-c", "16384", "-np", "4", "--jinja",
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_health(args.port)
        raw_client = OpenAI(base_url=f"http://127.0.0.1:{args.port}/v1", api_key="local", timeout=45.0)
        client: Any = raw_client
        if args.use_cognitive:
            sys.path.insert(0, str(INDUSTRY_BENCH_DIR))
            from ayo_nano_runtime import AyoNanoCognitiveClient  # noqa: E402
            client = AyoNanoCognitiveClient(raw_client)

        eval_res = evaluate_webshop(client, args.name, num_goals=args.num_goals, seed=0, max_workers=4)
        report = {
            "name": args.name,
            "file": mpath.name,
            "size_mb": size_mb,
            "use_cognitive": bool(args.use_cognitive),
            **eval_res["summary"],
            "episodes": eval_res["episodes"],
        }
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved report -> {out_path}", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
