#!/usr/bin/env python3
"""tools.route_quality.report

从一批 run_case_*.json 生成路线质量体检报告。

用法：
  python -m tools.route_quality.report --cases "logs/routes/run_case_*.json" --out logs/route_quality

输出：
- report_[timestamp].md: Markdown 格式的详细报告
- cases_[timestamp].csv: CSV 格式的指标汇总，便于排序和分析
"""

from __future__ import annotations

import argparse
import glob
import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class QualityMetrics:
    case_id: str
    geom_len: float | None = None
    g_cost_total: float | None = None
    turn_count: int | None = None
    max_turn_angle: float | None = None
    zigzag_score: float | None = None
    cost_p50: float | None = None
    cost_p90: float | None = None
    cost_p99: float | None = None
    invalid_crossings: int | None = None
    # for labeling
    snap_dist_px_start: float | None = None
    snap_dist_px_goal: float | None = None
    finite_frac: float | None = None
    tags: list[str] = field(default_factory=list)


def _calc_geom_len(path_ij: list[list[int]]) -> float:
    """按 1/sqrt(2) 累加几何长度"""
    if not path_ij or len(path_ij) < 2:
        return 0.0
    total_len = 0.0
    for i in range(len(path_ij) - 1):
        p1 = path_ij[i]
        p2 = path_ij[i+1]
        di, dj = abs(p1[0] - p2[0]), abs(p1[1] - p2[1])
        if di == 1 and dj == 1:
            total_len += np.sqrt(2)
        else:
            total_len += 1.0
    return total_len

def _calc_turn_metrics(path_ij: list[list[int]]) -> tuple[int, float]:
    """计算转弯次数和最大转角"""
    if len(path_ij) < 3:
        return 0, 0.0
    
    turn_count = 0
    max_angle = 0.0
    vectors = []
    for i in range(len(path_ij) - 1):
        p1 = np.array(path_ij[i])
        p2 = np.array(path_ij[i+1])
        vectors.append(p2 - p1)

    for i in range(len(vectors) - 1):
        v1 = vectors[i]
        v2 = vectors[i+1]
        if not np.array_equal(v1, v2):
            turn_count += 1
            angle = np.arccos(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
            max_angle = max(max_angle, np.degrees(angle))
            
    return turn_count, max_angle

def _calc_zigzag_score(path_ij: list[list[int]]) -> float:
    """计算连续转向比例"""
    if len(path_ij) < 3:
        return 0.0
    
    directions = []
    for i in range(len(path_ij) - 1):
        di = path_ij[i+1][0] - path_ij[i][0]
        dj = path_ij[i+1][1] - path_ij[i][1]
        directions.append((di, dj))

    zigzag_count = 0
    for i in range(len(directions) - 1):
        if directions[i] != directions[i+1]:
            zigzag_count += 1
            
    return zigzag_count / (len(directions) - 1) if len(directions) > 1 else 0.0

def _apply_labels(metrics: QualityMetrics) -> None:
    """自动打标签"""
    if metrics.snap_dist_px_start is not None and metrics.snap_dist_px_start > 100:
        metrics.tags.append("Snap过远(起)")
    if metrics.snap_dist_px_goal is not None and metrics.snap_dist_px_goal > 100:
        metrics.tags.append("Snap过远(终)")

    if metrics.cost_p99 is not None and metrics.cost_p99 > 1e6: # 假设一个很大的阈值
        metrics.tags.append("成本场问题(高cost)")
    if metrics.finite_frac is not None and metrics.finite_frac < 0.5:
        metrics.tags.append("成本场问题(低finite_frac)")

    if metrics.zigzag_score is not None and metrics.zigzag_score > 0.8:
        metrics.tags.append("算法/参数问题(高zigzag)")
    if metrics.turn_count is not None and metrics.turn_count > (metrics.geom_len or 0) * 0.5: # 粗略估计
        metrics.tags.append("算法/参数问题(高turn_count)")

def analyze_case(case_path: Path) -> QualityMetrics:
    """分析单个 case 文件并返回指标"""
    case_id = case_path.stem
    try:
        case = json.loads(case_path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"Error reading {case_path}: {e}")
        return QualityMetrics(case_id=case_id, tags=["read_error"])

    path_ij = case.get("astar_result", {}).get("path_ij", [])
    metrics = QualityMetrics(case_id=case_id)

    if path_ij:
        metrics.geom_len = _calc_geom_len(path_ij)
        metrics.turn_count, metrics.max_turn_angle = _calc_turn_metrics(path_ij)
        metrics.zigzag_score = _calc_zigzag_score(path_ij)

    metrics.g_cost_total = case.get("astar_result", {}).get("g_cost_total")
    
    # 补齐用于打标签的字段
    metrics.snap_dist_px_start = case.get("snap", {}).get("start_snap_dist_px")
    metrics.snap_dist_px_goal = case.get("snap", {}).get("goal_snap_dist_px")
    metrics.finite_frac = case.get("cost_field", {}).get("finite_frac")

    _apply_labels(metrics)
    return metrics

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True, help="Glob pattern for run_case_*.json files")
    ap.add_argument("--out", required=True, help="Output directory for reports")
    args = ap.parse_args()

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    case_files = [Path(p) for p in glob.glob(args.cases, recursive=True)]
    if not case_files:
        print(f"No cases found for pattern: {args.cases}")
        return

    all_metrics = [analyze_case(p) for p in case_files]

    # 生成 CSV
    ts = time.strftime("%Y%m%d_%H%M%S")
    df = pd.DataFrame([asdict(m) for m in all_metrics])
    csv_path = outdir / f"cases_{ts}.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    # 生成 MD 报告
    md_path = outdir / f"report_{ts}.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(f"# Route Quality Report ({ts})\n\n")
        f.write(f"- Total cases: {len(all_metrics)}\n")
        f.write(f"- CSV report: `{csv_path.name}`\n\n")

        # 异常排序
        df_sorted = df.sort_values(by="zigzag_score", ascending=False)
        f.write("## Cases by Zigzag Score (Descending)\n\n")
        f.write(df_sorted[["case_id", "zigzag_score", "turn_count", "geom_len", "tags"]].to_markdown(index=False))
        f.write("\n\n")

        f.write("## All Cases Details\n\n")
        f.write(df.to_markdown(index=False))

    print(f"Report generated at: {md_path}")

if __name__ == "__main__":
    main()
