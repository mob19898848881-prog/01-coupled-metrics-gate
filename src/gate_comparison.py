#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
逐项阈值 vs 整组配方：两种判定器在同一批样本上的行为对比
==========================================================

本脚本回答一个具体问题：
    **在同一批真实（或模拟）样本上，逐项阈值判定器与整组配方判定器
    的结论差多少？差在哪里？**

关键指标
------------------------------------------------------------------
  · 判定一致率（两种判定器给出相同结论的比例）
  · 逐项阈值独有判红 / 整组配方独有判红（分歧的方向）
  · 分歧样本的三项指标（分歧是否真的落在「每项都只差一点」的区域）

设计说明
------------------------------------------------------------------
本脚本默认使用**内置模拟语料**（不依赖外部文件），使任何人都能直接复现。
若提供 --corpus，则改用真实语料（章节切分规则见下）。

章节切分规则（公开，可复现）：
    匹配行首的「第N章 / 第N回 / 第N卷 / 第N篇 / 正文 第N章」类标记，
    过滤长度 < 400 字符的残段。

用法：
    python gate_comparison.py                       # 模拟语料，5000 样本
    python gate_comparison.py --corpus D:/novels --sample 3
    python gate_comparison.py --json out.json
"""
from __future__ import annotations

import argparse
import json
import random
import re
from datetime import datetime, timezone
from pathlib import Path

CJK_RE = re.compile(r"[一-鿿]")

ITEM_THRESHOLDS = {
    "avg_sentence_len": (20.7, 36.3),
    "short_ratio": (0.125, 0.3083),
    "dialogue_ratio": (0.1401, 0.349),
}

RECIPES = [
    {"name": "低对白叙述型", "avg_sentence_len": (6.3, 21.5),
     "short_ratio": (0.189, 0.899), "dialogue_ratio": (0.000, 0.108)},
    {"name": "中低对白型", "avg_sentence_len": (6.9, 23.8),
     "short_ratio": (0.115, 0.861), "dialogue_ratio": (0.126, 0.241)},
    {"name": "中对话型", "avg_sentence_len": (6.1, 25.1),
     "short_ratio": (0.091, 0.911), "dialogue_ratio": (0.252, 0.366)},
    {"name": "高对话型", "avg_sentence_len": (5.9, 21.1),
     "short_ratio": (0.177, 0.916), "dialogue_ratio": (0.393, 0.774)},
]

# 「每项都只差一点」的容差带：距各自边界多近算「接近」
NEAR_BOUNDARY_TOL = 0.03


def synth_sample(rng: random.Random) -> dict:
    """生成一个合理的文本结构样本（三项指标）。"""
    n_sent = rng.randint(40, 160)
    dlg_target = rng.uniform(0.0, 0.85)
    n_dlg = int(round(n_sent * dlg_target))
    n_dlg = max(0, min(n_sent, n_dlg))
    lens = [rng.uniform(1.0, 18.0) for _ in range(n_dlg)]
    lens += [rng.uniform(5.0, 62.0) for _ in range(n_sent - n_dlg)]
    total = sum(lens) or 1.0
    return {
        "avg_sentence_len": total / n_sent,
        "short_ratio": sum(1 for L in lens if L <= 10) / n_sent,
        "dialogue_ratio": sum(lens[:n_dlg]) / total,
    }


def item_verdict(m: dict) -> tuple[bool, list[str]]:
    fails = []
    for k, (lo, hi) in ITEM_THRESHOLDS.items():
        if not (lo <= m[k] <= hi):
            fails.append(f"{k}={m[k]:.3f}∉[{lo},{hi}]")
    return (not fails), fails


def group_verdict(m: dict) -> tuple[bool, str]:
    for r in RECIPES:
        if (r["avg_sentence_len"][0] <= m["avg_sentence_len"] <= r["avg_sentence_len"][1]
                and r["short_ratio"][0] <= m["short_ratio"] <= r["short_ratio"][1]
                and r["dialogue_ratio"][0] <= m["dialogue_ratio"] <= r["dialogue_ratio"][1]):
            return True, r["name"]
    return False, ""


def near_any_boundary(m: dict) -> bool:
    """三项中是否至少有一项距自身边界很近（相对区间宽度）。"""
    for k, (lo, hi) in ITEM_THRESHOLDS.items():
        w = max(hi - lo, 1e-9)
        if min(abs(m[k] - lo), abs(m[k] - hi)) / w < NEAR_BOUNDARY_TOL:
            return True
    return False


def all_three_near(m: dict) -> bool:
    """三项是否**都**距各自边界很近 —— 耦合失效的典型特征。"""
    for k, (lo, hi) in ITEM_THRESHOLDS.items():
        w = max(hi - lo, 1e-9)
        if min(abs(m[k] - lo), abs(m[k] - hi)) / w >= NEAR_BOUNDARY_TOL:
            return False
    return True


CHAPTER_PATTERNS = [
    re.compile(r"^\s*第\s*[0-9零一二三四五六七八九十百千两]+\s*[章节回卷部篇]\s*[^\n]{0,40}$"),
    re.compile(r"^\s*【第[0-9零一二三四五六七八九十百千两]+[章节卷]】"),
]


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


def metrics_from_text(text: str) -> dict:
    sents = [s for s in re.split(r"[。！？；…]+", text) if s.strip()]
    lens = [len(CJK_RE.findall(s)) for s in sents]
    lens = [L for L in lens if L > 0]
    total = sum(lens) or 1
    quoted = sum(len(CJK_RE.findall(m)) for m in re.findall(r"“[^”]*”", text))
    return {
        "avg_sentence_len": total / (len(lens) or 1),
        "short_ratio": sum(1 for L in lens if L <= 10) / (len(lens) or 1),
        "dialogue_ratio": quoted / total,
    }


def load_corpus(corpus: Path, per_book: int) -> list[dict]:
    out = []
    for bp in sorted(corpus.glob("*.txt")):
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
            out.append({"book": bp.stem, "metrics": metrics_from_text(ch)})
    return out


def run(n: int, seed: int, corpus: Path | None, per_book: int) -> dict:
    rng = random.Random(seed)
    if corpus and corpus.exists():
        samples = load_corpus(corpus, per_book)
        source = f"真实语料：{corpus}"
    else:
        samples = [{"book": f"synth_{i}", "metrics": synth_sample(rng)} for i in range(n)]
        source = f"模拟语料（seed={seed}, n={n}）"

    agree = item_red = group_red = both_red = 0
    disagreements = []
    for s in samples:
        m = s["metrics"]
        ip, ifails = item_verdict(m)
        gp, gname = group_verdict(m)
        if ip == gp:
            agree += 1
        else:
            item_red += (not ip) and gp
            group_red += ip and (not gp)
            both_red += (not ip) and (not gp)
            disagreements.append({
                "book": s["book"], "metrics": {k: round(v, 4) for k, v in m.items()},
                "item_pass": ip, "item_fails": ifails,
                "group_pass": gp, "group_recipe": gname,
                "all_three_near_boundary": all_three_near(m),
                "any_near_boundary": near_any_boundary(m),
            })

    N = len(samples)
    near_all = sum(1 for d in disagreements if d["all_three_near_boundary"])
    return {
        "ts": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "source": source,
        "n_samples": N,
        "item_thresholds": {k: list(v) for k, v in ITEM_THRESHOLDS.items()},
        "recipes": [{"name": r["name"], **{k: list(v) for k, v in r.items() if k != "name"}}
                    for r in RECIPES],
        "agreement": {
            "agreement_rate": round(agree / N, 4) if N else 0.0,
            "item_red_group_pass": item_red,
            "item_pass_group_red": group_red,
            "both_red": both_red,
            "n_disagreement": len(disagreements),
        },
        "coupling_failure_detected": {
            "definition": "三项指标都距各自边界很近（相对容差 < 3%）但组合不落入任何配方",
            "n_in_disagreements": near_all,
            "examples": [d for d in disagreements if d["all_three_near_boundary"]][:5],
        },
        "disagreements": disagreements[:40],
    }


def render(res: dict) -> str:
    L = []
    a = L.append
    a("=" * 76)
    a("逐项阈值 vs 整组配方 · 判定器行为对比")
    a("=" * 76)
    a(f"时间：{res['ts']}")
    a(f"样本源：{res['source']}  n={res['n_samples']}")
    a("")
    ag = res["agreement"]
    a("【一致性】")
    a(f"  两判定器一致率        {ag['agreement_rate']:.2%}")
    a(f"  分歧总数              {ag['n_disagreement']}")
    a(f"  逐项判红 / 整组放行   {ag['item_red_group_pass']}   ← 逐项过严")
    a(f"  逐项放行 / 整组判红   {ag['item_pass_group_red']}   ← 整组过严")
    a(f"  两者都判红            {ag['both_red']}")
    a("")
    cf = res["coupling_failure_detected"]
    a("【耦合失效检出】")
    a(f"  {cf['definition']}")
    a(f"  分歧样本中命中：{cf['n_in_disagreements']}")
    for e in cf["examples"][:3]:
        a(f"    {e['metrics']}  item={e['item_pass']} group={e['group_pass']}")
    a("")
    a("【读法】")
    a("  逐项判红 / 整组放行 = 逐项判定器过严，它把「指标组合不可行」")
    a("  误报成「单项超界」，给出的批评与真实原因无关。")
    a("  这正是整组判定要消除的错误。")
    a("=" * 76)
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--corpus", type=Path, help="真实语料目录（.txt）")
    ap.add_argument("--sample", type=int, default=3, help="每书抽章数")
    ap.add_argument("--json", help="结果 JSON 输出路径")
    args = ap.parse_args()
    res = run(args.n, args.seed, args.corpus, args.sample)
    print(render(res))
    if args.json:
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n已写出：{p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
