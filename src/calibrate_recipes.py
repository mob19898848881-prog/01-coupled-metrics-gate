#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
按单章口径从真实语料标定合法配方表
==================================

为什么是「单章口径」
------------------------------------------------------------------
配方区间若按**段落级均值**标定、却用于**单章**判定，会系统性误判：
实测单章级命中率仅 0.3%–13.5%，A/B 实测使红灯**增加 40 章**（方向完全错误）。

本脚本实现正确做法：
  1. 按章节标记切分语料 → 取**单章**为样本
  2. 对每个样本计算三项耦合指标
  3. 按对白占比分 4 层，**层间首尾相接不留缝隙**
  4. 每层取 P5–P95 作为配方区间（单章波动大，故取宽分位）
  5. 输出配方表 JSON + 覆盖率报告

用法：
    python calibrate_recipes.py --corpus D:/novels --sample 40 --per-book 6
    python calibrate_recipes.py --corpus D:/novels --out recipes.json
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

CJK_RE = re.compile(r"[一-鿿]")
QUOTE_RE = re.compile(r"“[^”]*”")

CHAPTER_PATTERNS = [
    re.compile(r"^\s*第\s*[0-9零一二三四五六七八九十百千两]+\s*[章节回卷部篇]\s*[^\n]{0,40}$"),
    re.compile(r"^\s*【第[0-9零一二三四五六七八九十百千两]+[章节卷]】"),
]

# 分位数
P_LOW, P_HIGH = 0.05, 0.95
# 对白占比分 4 层（层间首尾相接）
DIALOGUE_LAYERS = [(0.00, 0.108), (0.108, 0.241), (0.241, 0.366), (0.366, 1.00)]
LAYER_NAMES = ["低对白叙述型", "中低对白型", "中对话型", "高对话型"]


def read_text(p: Path) -> str:
    for enc in ("utf-8", "gb18030", "gbk", "utf-8-sig"):
        try:
            return p.read_text(encoding=enc, errors="strict")
        except (UnicodeDecodeError, LookupError):
            continue
    return p.read_text(encoding="utf-8", errors="ignore")


def split_chapters(text: str) -> list[str]:
    chapters, cur = [], []
    for ln in text.split("\n"):
        s = ln.strip()
        if s and any(p.match(s) for p in CHAPTER_PATTERNS):
            if cur:
                chapters.append("\n".join(cur))
            cur = [ln]
        else:
            cur.append(ln)
    if cur:
        chapters.append("\n".join(cur))
    return [c for c in chapters if len(c.strip()) > 400]


def metrics(text: str) -> dict | None:
    """三项耦合指标。口径：纯汉字数（与 sieve.count_words 一致 —— 单源真相）。"""
    sents = [s for s in re.split(r"[。！？；…]+", text) if s.strip()]
    lens = [len(CJK_RE.findall(s)) for s in sents]
    lens = [L for L in lens if L > 0]
    if not lens:
        return None
    total = sum(lens)
    quoted = sum(len(CJK_RE.findall(m)) for m in QUOTE_RE.findall(text))
    return {
        "avg_sentence_len": total / len(lens),
        "short_ratio": sum(1 for L in lens if L <= 10) / len(lens),
        "dialogue_ratio": quoted / total if total else 0.0,
    }


def q(vals: list[float], p: float) -> float:
    vs = sorted(vals)
    if not vs:
        return 0.0
    if len(vs) == 1:
        return vs[0]
    k = (len(vs) - 1) * p
    f = int(k)
    c = min(f + 1, len(vs) - 1)
    return vs[f] + (vs[c] - vs[f]) * (k - f)


def calibrate(corpus: Path, per_book: int, sample: int) -> dict:
    samples: list[dict] = []
    books = sorted(corpus.glob("*.txt"))
    for bp in books:
        try:
            chs = split_chapters(read_text(bp))
        except Exception:
            continue
        if not chs:
            continue
        if len(chs) > per_book:
            step = len(chs) / per_book
            picked = [chs[int(i * step)] for i in range(per_book)]
        else:
            picked = chs
        for ch in picked:
            m = metrics(ch)
            if m:
                samples.append({"book": bp.stem, **m})

    if not samples:
        return {"error": "无样本", "corpus": str(corpus)}

    recipes = {}
    layer_report = []
    for (lo, hi), name in zip(DIALOGUE_LAYERS, LAYER_NAMES):
        sub = [s for s in samples if lo <= s["dialogue_ratio"] <= hi]
        if len(sub) < 10:
            layer_report.append({"layer": name, "n": len(sub), "skipped": "样本不足 10"})
            continue
        a = [s["avg_sentence_len"] for s in sub]
        sr = [s["short_ratio"] for s in sub]
        recipes[name] = {
            "均句长": [round(q(a, P_LOW), 3), round(q(a, P_HIGH), 3)],
            "短句率(≤10字)": [round(q(sr, P_LOW), 4), round(q(sr, P_HIGH), 4)],
            "对白字数占比": [round(lo, 4), round(hi, 4)],
        }
        layer_report.append({
            "layer": name, "n": len(sub),
            "avg_sentence_len": [round(q(a, P_LOW), 3), round(q(a, P_HIGH), 3)],
            "short_ratio": [round(q(sr, P_LOW), 4), round(q(sr, P_HIGH), 4)],
            "dialogue_ratio": [lo, hi],
        })

    # 覆盖率：多少样本能命中任一配方
    matched = 0
    unmatched = []
    for s in samples:
        hit = False
        for name, spec in recipes.items():
            if (spec["均句长"][0] <= s["avg_sentence_len"] <= spec["均句长"][1]
                    and spec["短句率(≤10字)"][0] <= s["short_ratio"] <= spec["短句率(≤10字)"][1]
                    and spec["对白字数占比"][0] <= s["dialogue_ratio"] <= spec["对白字数占比"][1]):
                hit = True
                break
        if hit:
            matched += 1
        elif len(unmatched) < 10:
            unmatched.append({k: round(v, 4) if isinstance(v, float) else v
                              for k, v in s.items()})

    return {
        "ts": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "corpus": str(corpus),
        "n_books": len(books),
        "n_samples": len(samples),
        "percentiles": [P_LOW, P_HIGH],
        "layer_scheme": "按对白占比分 4 层，层间首尾相接不留缝隙",
        "recipes": recipes,
        "layer_report": layer_report,
        "coverage": {
            "matched": matched,
            "total": len(samples),
            "rate": round(matched / len(samples), 4) if samples else 0.0,
            "unmatched_examples": unmatched,
        },
    }


def render(res: dict) -> str:
    L = []
    a = L.append
    a("=" * 76)
    a("合法配方标定 · 单章口径")
    a("=" * 76)
    if "error" in res:
        a(f"错误：{res['error']}（corpus={res['corpus']}）")
        return "\n".join(L)
    a(f"语料：{res['corpus']}")
    a(f"书数 {res['n_books']} · 样本 {res['n_samples']} · 分位 P{int(res['percentiles'][0]*100)}–P{int(res['percentiles'][1]*100)}")
    a(f"分层：{res['layer_scheme']}")
    a("")
    a("【标定结果】")
    a(f"  {'配方':<16}{'样本':>7}{'均句长':>18}{'短句率':>18}{'对白占比':>16}")
    for r in res["layer_report"]:
        if r.get("skipped"):
            a(f"  {r['layer']:<16}{r['n']:>7}  [跳过：{r['skipped']}]")
            continue
        a(f"  {r['layer']:<16}{r['n']:>7}"
          f"{str(r['avg_sentence_len']):>18}{str(r['short_ratio']):>18}"
          f"{str(r['dialogue_ratio']):>16}")
    c = res["coverage"]
    a("")
    a("【覆盖率】")
    a(f"  命中任一配方：{c['matched']}/{c['total']} = {c['rate']:.2%}")
    a("")
    a("【输出配方 JSON】")
    a(json.dumps(res["recipes"], ensure_ascii=False, indent=2))
    a("")
    a("【未命中样本示例（应新增配方，而非放宽阈值）】")
    for u in c["unmatched_examples"][:5]:
        a(f"  {u}")
    a("=" * 76)
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, required=True, help="语料目录（.txt）")
    ap.add_argument("--per-book", type=int, default=6, help="每书抽章数")
    ap.add_argument("--sample", type=int, default=40, help="总样本上限（0=不限）")
    ap.add_argument("--out", type=Path, help="输出 JSON 路径")
    args = ap.parse_args()
    res = calibrate(args.corpus, args.per_book, args.sample)
    print(render(res))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n已写出：{args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
