#!/usr/bin/env python3
"""scripts/replay_route_case.py

严格复现 logs/routes/run_case_*.json：
- 重建同一份 cost_field（基于 case.cost_build_fingerprint）
- 使用同一 planner_entry / planner_params 运行
- 输出 summary.json + replay_diff.json（含差异点局部窗口）

用法：
  python scripts/replay_route_case.py --case logs/routes/run_case_YYYYMMDD_HHMMSS.json

约束：
- 若 case 缺少 cost_build_fingerprint，将无法严格复现（会直接报错）。
"""

from __future__ import annotations

# --- sys.path bootstrap (so this script works from any CWD) ---
import sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
# --- end bootstrap ---

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from arcticroute.core.astar import grid_astar_with_info
from arcticroute.core.cost import build_demo_cost, build_cost_from_real_env
from arcticroute.core.env_real import load_real_env_for_grid
from arcticroute.core.grid import make_demo_grid, load_real_grid_from_nc
from arcticroute.core.landmask import load_real_landmask_from_nc


def _ensure_list_path(path_ij: Any) -> list[list[int]]:
    if path_ij is None:
        return []
    out: list[list[int]] = []
    for p in path_ij:
        if isinstance(p, (list, tuple)) and len(p) == 2:
            out.append([int(p[0]), int(p[1])])
    return out


def _first_diff_index(a: list[list[int]], b: list[list[int]]) -> int | None:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    if len(a) != len(b):
        return n
    return None


def _window(seq: list[list[int]], idx: int, radius: int = 20) -> dict:
    lo = max(0, idx - radius)
    hi = min(len(seq), idx + radius + 1)
    return {"lo": lo, "hi": hi, "items": seq[lo:hi]}


def _rebuild_cost_field(case: dict) -> tuple[Any, dict]:
    """根据 cost_build_spec 重建 cost_field，并严格校验 fingerprint 一致性。"""
    fp_hash = case.get("cost_build_fingerprint")
    if not isinstance(fp_hash, str) or not fp_hash:
        raise RuntimeError("strict replay requires non-empty cost_build_fingerprint string in case")

    spec = case.get("cost_build_spec")
    if not isinstance(spec, dict):
        raise RuntimeError("strict replay requires cost_build_spec dict in run_case (old case incompatible)")

    # 重新计算 fingerprint，必须一致
    from arcticroute.core.astar import _compute_cost_build_fingerprint

    cost_build_params = spec.get("cost_build_params") or {}
    grid_meta = spec.get("grid_meta") or {}
    scenario_key = spec.get("scenario_key")

    recomputed_fp = _compute_cost_build_fingerprint(cost_build_params, grid_meta, scenario_key)
    if recomputed_fp != fp_hash:
        raise RuntimeError(f"fingerprint mismatch: case={fp_hash} recomputed={recomputed_fp}")

    kind = spec.get("kind", "demo")

    # ---------------- build grid ----------------
    grid_shape = tuple(spec.get("grid_meta", {}).get("shape", (40, 80)))
    ny, nx = int(grid_shape[0]), int(grid_shape[1])
    grid_kind = spec.get("grid_meta", {}).get("kind", "demo")

    if grid_kind == "real_nc":
        # 需要 scenario_key 带 ym
        ym = (scenario_key or {}) if isinstance(scenario_key, int) else None
        if ym is None:
            raise RuntimeError("real_nc grid requires scenario_key=ym (int yyyymm)")
        grid = load_real_grid_from_nc(ym)
        if grid is None:
            raise RuntimeError(f"failed to load real grid for ym={ym}")
        land_mask = load_real_landmask_from_nc(grid)
        if land_mask is None:
            _, land_mask = make_demo_grid(ny=grid.shape()[0], nx=grid.shape()[1])
    else:
        grid, land_mask = make_demo_grid(ny=ny, nx=nx)

    # ---------------- build cost ----------------
    if kind in ("demo", "unknown"):
        params = cost_build_params
        cost_field = build_demo_cost(
            grid,
            land_mask,
            ice_penalty=float(params.get("ice_penalty", 4.0)),
            ice_lat_threshold=float(params.get("ice_lat_threshold", 75.0)),
            w_ais=float(params.get("w_ais", 0.0)),
            ais_density_path=params.get("ais_density_path"),
            w_ais_corridor=float(params.get("w_ais_corridor", 0.0)),
            w_ais_congestion=float(params.get("w_ais_congestion", 0.0)),
        )
        meta = {"grid_kind": grid_kind, "kind": kind}
        return cost_field, meta

    if kind == "real_env":
        ym = cost_build_params.get("ym") or scenario_key
        if ym is None:
            raise RuntimeError("real_env requires ym in cost_build_params or scenario_key")
        env = load_real_env_for_grid(ym=ym)
        params = cost_build_params
        cost_field = build_cost_from_real_env(
            grid,
            land_mask,
            env,
            ice_penalty=float(params.get("ice_penalty", 4.0)),
            wave_penalty=float(params.get("wave_penalty", 0.0)),
            vessel_profile=None,
            ice_class_soft_weight=float(params.get("ice_class_soft_weight", 3.0)),
            ym=ym,
            w_edl=float(params.get("w_edl", 0.0)),
            use_edl=bool(params.get("use_edl", False)),
            use_edl_uncertainty=bool(params.get("use_edl_uncertainty", False)),
            edl_uncertainty_weight=float(params.get("edl_uncertainty_weight", 0.0)),
            ais_density=None,
            ais_weight=float(params.get("ais_weight", 0.0)),
            ais_density_path=params.get("ais_density_path"),
            w_ais_corridor=float(params.get("w_ais_corridor", 0.0)),
            w_ais_congestion=float(params.get("w_ais_congestion", 0.0)),
            w_ais=params.get("w_ais"),
            sic_exp=params.get("sic_exp"),
            wave_exp=params.get("wave_exp"),
            scenario_name=params.get("scenario_name"),
        )
        meta = {"grid_kind": grid_kind, "kind": kind, "ym": ym}
        return cost_field, meta

    raise RuntimeError(f"unsupported cost_build_spec.kind={kind}")

    # grid
    grid_kind = fp.get("grid", {}).get("kind", "demo")
    if grid_kind == "real_nc":
        ym = fp.get("scenario", {}).get("ym")
        if not ym:
            raise ValueError("real grid requires scenario.ym")
        grid = load_real_grid_from_nc(ym)
        if grid is None:
            raise ValueError(f"failed to load real grid for ym={ym}")
        land_mask = load_real_landmask_from_nc(grid)
        if land_mask is None:
            # fallback to demo landmask with same shape
            _, land_mask = make_demo_grid(ny=grid.shape()[0], nx=grid.shape()[1])
    else:
        # demo grid
        ny, nx = fp.get("grid", {}).get("shape", (40, 80))
        grid, land_mask = make_demo_grid(ny=int(ny), nx=int(nx))

    # cost
    if kind == "demo":
        params = fp.get("params", {})
        cost_field = build_demo_cost(
            grid,
            land_mask,
            ice_penalty=float(params.get("ice_penalty", 4.0)),
            ice_lat_threshold=float(params.get("ice_lat_threshold", 75.0)),
            w_ais=float(params.get("w_ais", 0.0)),
            ais_density_path=params.get("ais_density_path"),
            w_ais_corridor=float(params.get("w_ais_corridor", 0.0)),
            w_ais_congestion=float(params.get("w_ais_congestion", 0.0)),
        )
        meta = {"grid_kind": grid_kind, "kind": kind}
        return cost_field, meta

    # real_env
    scenario = fp.get("scenario", {})
    ym = scenario.get("ym")
    if not ym:
        raise ValueError("real_env requires scenario.ym")

    env = load_real_env_for_grid(ym=ym)
    params = fp.get("params", {})

    cost_field = build_cost_from_real_env(
        grid,
        land_mask,
        env,
        ice_penalty=float(params.get("ice_penalty", 4.0)),
        wave_penalty=float(params.get("wave_penalty", 0.0)),
        vessel_profile=None,
        ice_class_soft_weight=float(params.get("ice_class_soft_weight", 3.0)),
        ym=ym,
        w_edl=float(params.get("w_edl", 0.0)),
        use_edl=bool(params.get("use_edl", False)),
        use_edl_uncertainty=bool(params.get("use_edl_uncertainty", False)),
        edl_uncertainty_weight=float(params.get("edl_uncertainty_weight", 0.0)),
        ais_density=None,
        ais_weight=float(params.get("ais_weight", 0.0)),
        ais_density_path=params.get("ais_density_path"),
        w_ais_corridor=float(params.get("w_ais_corridor", 0.0)),
        w_ais_congestion=float(params.get("w_ais_congestion", 0.0)),
        w_ais=params.get("w_ais"),
        sic_exp=params.get("sic_exp"),
        wave_exp=params.get("wave_exp"),
        scenario_name=scenario.get("name"),
    )
    meta = {"grid_kind": grid_kind, "kind": kind, "ym": ym}
    return cost_field, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True, help="path to run_case_*.json")
    args = ap.parse_args()

    case_path = Path(args.case)
    case = json.loads(case_path.read_text(encoding="utf-8"))

    ts = time.strftime("%Y%m%d_%H%M%S")
    outdir = Path("logs") / "routes" / f"replay_{case_path.stem}_{ts}"
    outdir.mkdir(parents=True, exist_ok=True)

    # 1) strict rebuild cost_field
    cost_field, rebuild_meta = _rebuild_cost_field(case)

    # 2) run planner with same snapped ij + params
    start_ij = tuple(case.get("snapped_start_ij") or case.get("snap", {}).get("start_ij"))
    goal_ij = tuple(case.get("snapped_goal_ij") or case.get("snap", {}).get("goal_ij"))

    planner_params = case.get("planner_params") or {}
    neighbor8 = bool(planner_params.get("neighbor8", True))
    max_expansions = planner_params.get("max_expansions")

    res_replay = grid_astar_with_info(
        cost_field,
        start_ij=start_ij,
        goal_ij=goal_ij,
        neighbor8=neighbor8,
        max_expansions=max_expansions,
    )

    path_replay = [[int(i), int(j)] for (i, j) in res_replay.path_ij]
    reachable_replay = bool(res_replay.reachable)

    # 3) compare
    path_orig = _ensure_list_path(case.get("astar_result", {}).get("path_ij"))
    reachable_orig = bool(case.get("astar_result", {}).get("reachable"))

    snapped_start_orig = case.get("snapped_start_ij")
    snapped_goal_orig = case.get("snapped_goal_ij")

    same_snapped = (list(start_ij) == (snapped_start_orig or list(start_ij))) and (list(goal_ij) == (snapped_goal_orig or list(goal_ij)))
    same_reachable = reachable_orig == reachable_replay
    same_path = path_orig == path_replay

    diff_idx = _first_diff_index(path_orig, path_replay)

    diff = {
        "case_path": str(case_path),
        "timestamp": ts,
        "checks": {
            "snapped_start_goal_same": same_snapped,
            "reachable_same": same_reachable,
            "path_same": same_path,
        },
        "orig": {
            "snapped_start_ij": snapped_start_orig,
            "snapped_goal_ij": snapped_goal_orig,
            "reachable": reachable_orig,
            "path_len": len(path_orig),
            "g_cost_total": case.get("astar_result", {}).get("g_cost_total"),
        },
        "replay": {
            "snapped_start_ij": list(start_ij),
            "snapped_goal_ij": list(goal_ij),
            "reachable": reachable_replay,
            "path_len": len(path_replay),
            "g_cost_total": res_replay.g_cost_total,
        },
        "first_diff_index": diff_idx,
        "local_window": None,
        "rebuild_meta": rebuild_meta,
    }

    if diff_idx is not None:
        diff["local_window"] = {
            "orig": _window(path_orig, diff_idx, radius=20),
            "replay": _window(path_replay, diff_idx, radius=20),
        }

    summary = {
        "case_path": str(case_path),
        "timestamp": ts,
        "planner_entry": case.get("planner_entry"),
        "planner_params": planner_params,
        "rebuild_meta": rebuild_meta,
        "result": {
            "reachable": reachable_replay,
            "expanded": res_replay.expanded,
            "path_length": len(path_replay),
            "g_cost_total": res_replay.g_cost_total,
        },
    }

    (outdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (outdir / "replay_diff.json").write_text(json.dumps(diff, ensure_ascii=False, indent=2), encoding="utf-8")

    print(outdir)


if __name__ == "__main__":
    main()
