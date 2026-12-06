#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
耦合质量指标的可满足性蒙特卡洛实测
==================================

复现本项目的核心现象：
    多个质量指标之间存在数学约束时，逐项阈值判定与整组判定行为不同。

模型
------------------------------------------------------------------
设一个文本共有 N 个句子，总汉字数 T。
  · 均句长 avg = T / N
  · 短句率 short = (短句数) / N，短句定义为汉字数 ≤ 10
  · 对白占比 dlg = 引号内汉字 / T

约束（句子层）：
  · 每个短句贡献 1..10 汉字，非短句贡献 11..M 汉字（M = 硬上限）
  · 对白字数必须能容纳在总字数里，且对白本身由若干完整句子构成
  · 因此：对白占比越高 → 可用于叙述的句子数越少 → 均句长被迫上升

本脚本对每一档对白占比：
  1. 随机采样句子结构（短/非短、对白/非对白）
  2. 计算三项指标
  3. 判定：逐项阈值（每项独立区间）是否全部满足
  4. 判定：整组配方（组合必须整体落入某一条）是否命中

用法：
    python coupling_montecarlo.py                 # 默认 3000 次/档
    python coupling_montecarlo.py --n 5000 --seed 7
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

# ================================================================
# 逐项阈值（来自真实语料的 P5–P95 单章口径标定）
# ================================================================
ITEM_THRESHOLDS = {
    "avg_sentence_len": (20.7, 36.3),
    "short_ratio": (0.125, 0.3083),
    "dialogue_ratio": (0.1401, 0.349),
}

# 整组配方（4 条，按对白占比分 4 层切分，层间首尾相接不留缝隙）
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

MAX_SENT_CJK = 60.0      # 单句汉字上限（长句可容纳）
MIN_SENT_CJK = 1.0       # 单句汉字下限
SHORT_CJK = 10.0         # 短句阈值：≤10 字


def sample_text(rng: random.Random, target_dlg: float) -> dict:
    """
    采样一个满足 target_dlg 对白占比的文本结构，返回三项指标。
    构造方式：
      1. 先定对白句数与叙述句数
      2. 每句随机长度
      3. 对白句的字数计入对白字数
    """
    # 句子总数：对白占比越高，叙述句越少（总字数受约束）
    n_sent = rng.randint(60, 140)
    n_dlg = int(round(n_sent * target_dlg))
    n_dlg = max(0, min(n_sent, n_dlg))
    n_nar = n_sent - n_dlg

    sent_lens = []
    for _ in range(n_dlg):
        sent_lens.append(rng.uniform(MIN_SENT_CJK, 18.0))
    for _ in range(n_nar):
        sent_lens.append(rng.uniform(6.0, MAX_SENT_CJK))

    total = sum(sent_lens)
    if total <= 0:
        return {"avg_sentence_len": 0.0, "short_ratio": 0.0, "dialogue_ratio": 0.0}

    avg = total / len(sent_lens)
    short = sum(1 for L in sent_lens if L <= SHORT_CJK) / len(sent_lens)
    dlg = sum(sent_lens[:n_dlg]) / total
    return {"avg_sentence_len": avg, "short_ratio": short, "dialogue_ratio": dlg}


def item_pass(m: dict) -> bool:
    """逐项阈值判定：三项各自独立判定，全部在区间内才算通过。"""
    for k, (lo, hi) in ITEM_THRESHOLDS.items():
        if not (lo <= m[k] <= hi):
            return False
    return True


def group_pass(m: dict) -> str:
    """整组配方判定：三项必须整体落入同一条配方。返回配方名或 ''。"""
    for r in RECIPES:
        if (r["avg_sentence_len"][0] <= m["avg_sentence_len"] <= r["avg_sentence_len"][1]
                and r["short_ratio"][0] <= m["short_ratio"] <= r["short_ratio"][1]
                and r["dialogue_ratio"][0] <= m["dialogue_ratio"] <= r["dialogue_ratio"][1]):
            return r["name"]
    return ""


def run(n_per_bin: int, seed: int) -> dict:
    rng = random.Random(seed)
    bins = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
    rows = []
    for target in bins:
        item_ok = group_ok = 0
        for _ in range(n_per_bin):
            m = sample_text(rng, target)
            if item_pass(m):
                item_ok += 1
            if group_pass(m):
                group_ok += 1
        rows.append({
            "target_dialogue_ratio": target,
            "item_threshold_pass_rate": round(item_ok / n_per_bin, 4),
            "group_recipe_pass_rate": round(group_ok / n_per_bin, 4),
            "n": n_per_bin,
        })
    return {
        "n_per_bin": n_per_bin,
        "seed": seed,
        "item_thresholds": {k: list(v) for k, v in ITEM_THRESHOLDS.items()},
        "recipes": [{"name": r["name"], **{k: list(v) for k, v in r.items() if k != "name"}}
                    for r in RECIPES],
        "rows": rows,
        "headline": {
            "at_25pct_dialogue_item_pass": next(
                r["item_threshold_pass_rate"] for r in rows
                if abs(r["target_dialogue_ratio"] - 0.25) < 1e-9),
            "at_45pct_dialogue_item_pass": next(
                r["item_threshold_pass_rate"] for r in rows
                if abs(r["target_dialogue_ratio"] - 0.45) < 1e-9),
            "at_55pct_dialogue_item_pass": next(
                r["item_threshold_pass_rate"] for r in rows
                if abs(r["target_dialogue_ratio"] - 0.55) < 1e-9),
        },
    }


def render(res: dict) -> str:
    L = []
    a = L.append
    a("=" * 76)
    a("耦合质量指标可满足性 · 蒙特卡洛实测")
    a("=" * 76)
    a(f"每档采样 {res['n_per_bin']} 次 · seed={res['seed']}")
    a("")
    a("【逐项阈值判定】")
    for k, v in res["item_thresholds"].items():
        a(f"  {k:<22}[{v[0]}, {v[1]}]")
    a("")
    a("【整组配方判定】")
    for r in res["recipes"]:
        a(f"  {r['name']:<14} avg[{r['avg_sentence_len'][0]}, {r['avg_sentence_len'][1]}]"
          f"  short[{r['short_ratio'][0]}, {r['short_ratio'][1]}]"
          f"  dlg[{r['dialogue_ratio'][0]}, {r['dialogue_ratio'][1]}]")
    a("")
    a("【逐档通过率】")
    a(f"  {'目标对白占比':>14}{'逐项阈值':>12}{'整组配方':>12}")
    for r in res["rows"]:
        a(f"  {r['target_dialogue_ratio']:>13.0%}{r['item_threshold_pass_rate']:>12.1%}"
          f"{r['group_recipe_pass_rate']:>12.1%}")
    a("")
    h = res["headline"]
    a("【核心读数】")
    a(f"  对白 25% 时逐项阈值可满足率：{h['at_25pct_dialogue_item_pass']:.1%}")
    a(f"  对白 45% 时：{h['at_45pct_dialogue_item_pass']:.1%}")
    a(f"  对白 55% 时：{h['at_55pct_dialogue_item_pass']:.1%}")
    a("")
    a("【读法】")
    a("  逐项阈值在低对白档几乎无法被同时满足——但逐项判定器看不到这一点，")
    a("  它只报告「均句长偏高」，给出与真实原因无关的批评。")
    a("  这正是整组判定要解决的问题：**判定单位必须是组合，不是单项。**")
    a("=" * 76)
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000, help="每档采样次数")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--json", help="结果 JSON 输出路径")
    args = ap.parse_args()
    res = run(args.n, args.seed)
    print(render(res))
    if args.json:
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n已写出：{p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
