"""
A* 路由算法模块。

提供 A* 寻路算法的实现。
"""

from __future__ import annotations

import heapq
import hashlib
import json
from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np

from .cost import CostField, compute_grid_signature
from .grid import Grid2D


@dataclass
class AStarResult:
    path_ij: list[tuple[int, int]]
    reachable: bool
    reason: Optional[str]
    expanded: int
    g_cost_total: float | None = None  # 最终累计代价（与 cost_field 口径一致）


def grid_astar(
    cost_field: CostField,
    start_ij: tuple[int, int],
    goal_ij: tuple[int, int],
    neighbor8: bool = True,
) -> list[tuple[int, int]]:
    """
    兼容旧接口：仅返回路径索引列表；若不可达则返回空列表。
    """
    res = grid_astar_with_info(cost_field, start_ij, goal_ij, neighbor8=neighbor8)
    return res.path_ij


def grid_astar_with_info(
    cost_field: CostField,
    start_ij: tuple[int, int],
    goal_ij: tuple[int, int],
    neighbor8: bool = True,
    max_expansions: int | None = None,
) -> AStarResult:
    """
    在 cost_field.cost 上做 A* 网格搜索，返回带可达性与失败原因的信息。

    失败原因：
      - start_blocked / goal_blocked
      - max_expansions_reached
      - no_path（open set 耗尽）
    """
    cost = cost_field.cost
    land_mask = cost_field.land_mask
    ny, nx = cost.shape

    # 检查起点和终点是否有效
    si, sj = start_ij
    gi, gj = goal_ij

    if not (0 <= si < ny and 0 <= sj < nx):
        return AStarResult([], False, "start_blocked", 0, g_cost_total=None)
    if not (0 <= gi < ny and 0 <= gj < nx):
        return AStarResult([], False, "goal_blocked", 0, g_cost_total=None)

    if land_mask[si, sj] or np.isinf(cost[si, sj]):
        return AStarResult([], False, "start_blocked", 0, g_cost_total=None)
    if land_mask[gi, gj] or np.isinf(cost[gi, gj]):
        return AStarResult([], False, "goal_blocked", 0, g_cost_total=None)

    # 定义邻接关系
    if neighbor8:
        directions = [
            (-1, -1),
            (-1, 0),
            (-1, 1),
            (0, -1),
            (0, 1),
            (1, -1),
            (1, 0),
            (1, 1),
        ]
        step_costs = [
            np.sqrt(2),
            1.0,
            np.sqrt(2),
            1.0,
            1.0,
            np.sqrt(2),
            1.0,
            np.sqrt(2),
        ]
    else:
        directions = [(-1, 0), (0, -1), (0, 1), (1, 0)]
        step_costs = [1.0, 1.0, 1.0, 1.0]

    # A*
    open_set: list[tuple[float, tuple[int, int]]] = []
    heapq.heappush(open_set, (0.0, start_ij))

    g_score = {start_ij: 0.0}
    f_score = {start_ij: _heuristic(start_ij, goal_ij)}
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    closed_set: set[tuple[int, int]] = set()

    expanded = 0

    while open_set:
        _, current = heapq.heappop(open_set)

        if current in closed_set:
            continue

        if max_expansions is not None and expanded >= max_expansions:
            return AStarResult([], False, "max_expansions_reached", expanded, g_cost_total=None)

        if current == goal_ij:
            # 重建路径
            path: list[tuple[int, int]] = []
            node = goal_ij
            while node in came_from:
                path.append(node)
                node = came_from[node]
            path.append(start_ij)
            path.reverse()
            g_total = g_score.get(goal_ij)
            return AStarResult(path, True, None, expanded, g_cost_total=g_total)

        closed_set.add(current)
        ci, cj = current
        expanded += 1

        # 探索邻接格点
        for (di, dj), step_cost in zip(directions, step_costs):
            ni, nj = ci + di, cj + dj

            # 边界检查
            if not (0 <= ni < ny and 0 <= nj < nx):
                continue

            # 不能走陆地或无穷成本
            if land_mask[ni, nj] or np.isinf(cost[ni, nj]):
                continue

            if (ni, nj) in closed_set:
                continue

            # 计算新的 g_score
            tentative_g = g_score[current] + step_cost * cost[ni, nj]

            if (ni, nj) not in g_score or tentative_g < g_score[(ni, nj)]:
                came_from[(ni, nj)] = current
                g_score[(ni, nj)] = tentative_g
                f = tentative_g + _heuristic((ni, nj), goal_ij)
                f_score[(ni, nj)] = f
                heapq.heappush(open_set, (f, (ni, nj)))

    # 不可达
    return AStarResult([], False, "no_path", expanded, g_cost_total=None)


def _stable_json_dumps(obj) -> str:
    """稳定序列化：用于指纹/缓存 key。

    - sort_keys=True 确保键顺序稳定
    - separators 压缩输出，避免空白差异
    - default=str 兜底 numpy / Path 等不可 JSON 的对象
    """
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _compute_cost_build_fingerprint(cost_build_params: dict | None, grid_or_grid_meta: Grid2D | dict, scenario_key: str | None) -> str:
    """基于 cost_build_params + grid_meta + scenario_key 生成稳定 sha256 指纹。

    约束：必须返回非空字符串（即使输入缺失也要给出稳定结果）。
    """
    cbp = dict(cost_build_params or {})

    # 防止“把指纹本身再参与指纹计算”导致自引用/不稳定
    cbp.pop("cost_build_fingerprint", None)

    # grid_meta：只取稳定且必要的信息（形状 + grid_signature + 可选 name）
    if isinstance(grid_or_grid_meta, dict):
        grid_meta = grid_or_grid_meta
    else:
        grid = grid_or_grid_meta
        try:
            grid_sig = compute_grid_signature(grid)
        except Exception:
            grid_sig = None
        grid_meta = {
            "shape": list(grid.shape()),
            "grid_signature": grid_sig,
            "name": cbp.get("grid_name"),
        }

    payload = {
        "scenario_key": scenario_key or cbp.get("scenario") or "",
        "grid_meta": grid_meta,
        "cost_build_params": cbp,
    }

    raw = _stable_json_dumps(payload).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _heuristic(current: tuple[int, int], goal: tuple[int, int]) -> float:
    """欧氏距离启发函数。"""
    ci, cj = current
    gi, gj = goal
    di = gi - ci
    dj = gj - cj
    return np.hypot(di, dj)


def _nearest_ocean_cell(
    grid: Grid2D,
    land_mask: np.ndarray,
    lat: float,
    lon: float,
    max_radius: int = 10,
) -> tuple[int, int] | None:
    """
    在 (i0,j0) 附近一个小方框内（半径 max_radius）找最近的海洋格点。

    找不到则返回 None。

    Args:
        grid: Grid2D 对象
        land_mask: bool 数组，True = 陆地
        lat: 目标纬度
        lon: 目标经度
        max_radius: 搜索半径（格点数）

    Returns:
        (i, j) 或 None
    """
    # 先找最近的格点
    lat2d = grid.lat2d
    lon2d = grid.lon2d
    ny, nx = grid.shape()

    # 计算距离
    dist = np.sqrt((lat2d - lat) ** 2 + (lon2d - lon) ** 2)
    i0, j0 = np.unravel_index(np.argmin(dist), dist.shape)

    # 在半径内搜索海洋格点
    best_cell = None
    best_dist = float("inf")

    for di in range(-max_radius, max_radius + 1):
        for dj in range(-max_radius, max_radius + 1):
            ni, nj = i0 + di, j0 + dj

            if not (0 <= ni < ny and 0 <= nj < nx):
                continue

            if land_mask[ni, nj]:
                continue

            # 这是一个海洋格点，计算距离
            cell_dist = np.sqrt((lat2d[ni, nj] - lat) ** 2 + (lon2d[ni, nj] - lon) ** 2)
            if cell_dist < best_dist:
                best_dist = cell_dist
                best_cell = (ni, nj)

    return best_cell


@dataclass
class PlanRouteResult:
    path_latlon: list[tuple[float, float]]
    reachable: bool
    reason: Optional[str]
    expanded: int
    start_ij: Optional[tuple[int, int]]
    goal_ij: Optional[tuple[int, int]]
    snapped_start: Optional[tuple[float, float]]
    snapped_goal: Optional[tuple[float, float]]
    cost_build_params: dict | None = None  # for replay logging


def plan_route_latlon(
    cost_field: CostField,
    start_lat: float,
    start_lon: float,
    end_lat: float,
    end_lon: float,
    neighbor8: bool = True,
    return_info: bool = False,
    max_expansions: int | None = None,
    cost_build_params: dict | None = None,
) -> list[tuple[float, float]] | PlanRouteResult:
    """
    兼容旧接口：默认返回路径列表；若 return_info=True 则返回 PlanRouteResult。
    """
    res = plan_route_latlon_with_info(
        cost_field,
        start_lat,
        start_lon,
        end_lat,
        end_lon,
        neighbor8=neighbor8,
        max_expansions=max_expansions,
        cost_build_params=cost_build_params,
    )
    return res if return_info else res.path_latlon


def plan_route_latlon_with_info(
    cost_field: CostField,
    start_lat: float,
    start_lon: float,
    end_lat: float,
    end_lon: float,
    neighbor8: bool = True,
    max_expansions: int | None = None,
    cost_build_params: dict | None = None,
) -> PlanRouteResult:
    """
    在给定 CostField 上，以经纬度为输入规划一条路径，并返回诊断信息。
    """
    import json, time
    from pathlib import Path

    from .snap import latlon_to_seed_ij, snap_to_valid_cell

    grid = cost_field.grid

    # 1) lat/lon -> seed_ij（能力探测 + fallback）
    si, sj, start_seed_diag = latlon_to_seed_ij(grid, start_lat, start_lon)
    gi, gj, goal_seed_diag = latlon_to_seed_ij(grid, end_lat, end_lon)

    # 2) seed_ij -> snapped valid cell
    start_ij, start_snap_diag = snap_to_valid_cell(cost_field, (si, sj))
    if start_ij is None:
        # 落盘 debug json
        ts = time.strftime("%Y%m%d_%H%M%S")
        outdir = Path("logs") / "system_health_check"
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / f"snap_debug_{ts}.json").write_text(
            json.dumps({"start_seed": start_seed_diag, "start_snap": start_snap_diag}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return PlanRouteResult([], False, "no_valid_start_cell_found", 0, None, None, None, None, cost_build_params=cost_build_params)

    goal_ij, goal_snap_diag = snap_to_valid_cell(cost_field, (gi, gj))
    if goal_ij is None:
        ts = time.strftime("%Y%m%d_%H%M%S")
        outdir = Path("logs") / "system_health_check"
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / f"snap_debug_{ts}.json").write_text(
            json.dumps({"goal_seed": goal_seed_diag, "goal_snap": goal_snap_diag}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return PlanRouteResult([], False, "no_valid_goal_cell_found", 0, start_ij, None, None, None, cost_build_params=cost_build_params)

    # 3) 记录诊断信息
    diag = {
        "start_seed": start_seed_diag,
        "start_snap": start_snap_diag,
        "goal_seed": goal_seed_diag,
        "goal_snap": goal_snap_diag,
    }

    # 4) 调用 A* 算法
    res = grid_astar_with_info(cost_field, start_ij, goal_ij, neighbor8=neighbor8, max_expansions=max_expansions)
    
    # 5) 记录运行快照（无论成功/失败）
    ts = time.strftime("%Y%m%d_%H%M%S")
    outdir = Path("logs") / "routes"
    outdir.mkdir(parents=True, exist_ok=True)
    # grid meta (用于严格复现定位同一张网格)
    try:
        grid_sig = compute_grid_signature(grid)
    except Exception:
        grid_sig = None

    grid_meta = {
        "shape": list(grid.shape()),
        "grid_signature": grid_sig,
        "name": (cost_build_params or {}).get("grid_name"),
    }

    # 由上层调用方传入（否则无法严格复现 cost_field）
    scenario_key = (cost_build_params or {}).get("scenario")
    kind = (cost_build_params or {}).get("kind") or (cost_build_params or {}).get("cost_kind")

    cost_build_spec = {
        "kind": kind or "unknown",
        "scenario_key": scenario_key,
        "cost_build_params": (cost_build_params or {}),
        "grid_meta": grid_meta,
    }

    case_data = {
        "timestamp": ts,
        # === 严格复现所需字段（最小闭环） ===
        "planner_entry": "plan_route_latlon_with_info",
        "planner_params": {
            "neighbor8": neighbor8,
            "max_expansions": max_expansions,
            "tie_break": None,
        },
        "scenario": scenario_key,
        "cost_build_spec": cost_build_spec,
        "cost_build_fingerprint": _compute_cost_build_fingerprint((cost_build_params or {}), grid, scenario_key),
        "grid_meta": grid_meta,
        "snapped_start_ij": list(start_ij) if start_ij is not None else None,
        "snapped_goal_ij": list(goal_ij) if goal_ij is not None else None,

        # === 原始输入 ===
        "input": {
            "start_latlon": [start_lat, start_lon],
            "goal_latlon": [end_lat, end_lon],
            "neighbor8": neighbor8,
            "max_expansions": max_expansions,
        },
        "snap": {
            "start_ij": start_ij,
            "goal_ij": goal_ij,
            "start_snap_reason": start_snap_diag["snap_reason"],
            "goal_snap_reason": goal_snap_diag["snap_reason"],
            "start_snap_dist_px": start_snap_diag["snap_dist_px"],
            "goal_snap_dist_px": goal_snap_diag["snap_dist_px"],
        },
        "cost_field": {
            "shape": list(cost_field.cost.shape),
            "finite_frac": float(np.isfinite(cost_field.cost).mean()),
            "min_cost": float(np.nanmin(cost_field.cost)),
            "max_cost": float(np.nanmax(cost_field.cost)),
        },
        "astar_result": {
            "reachable": res.reachable,
            "reason": res.reason,
            "expanded": res.expanded,
            "path_ij": res.path_ij if hasattr(res, 'path_ij') else None,
            "path_length": len(res.path_ij) if hasattr(res, 'path_ij') else 0,
            "g_cost_total": res.g_cost_total,
        },
        "diagnostics": diag,
    }
    (outdir / f"run_case_{ts}.json").write_text(
        json.dumps(case_data, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    if not res.reachable or not res.path_ij:
        # 生成吸附后的经纬度信息（起终点）
        s_latlon = (grid.lat2d[start_ij[0], start_ij[1]], grid.lon2d[start_ij[0], start_ij[1]]) if start_ij is not None else None
        g_latlon = (grid.lat2d[goal_ij[0], goal_ij[1]], grid.lon2d[goal_ij[0], goal_ij[1]]) if goal_ij is not None else None
        return PlanRouteResult([], False, res.reason, res.expanded, start_ij, goal_ij, s_latlon, g_latlon, cost_build_params=cost_build_params)

    # 6) 将路径转换为 lat/lon
    path_latlon = []
    for i, j in res.path_ij:
        path_latlon.append((grid.lat2d[i, j], grid.lon2d[i, j]))

    s_latlon = (grid.lat2d[start_ij[0], start_ij[1]], grid.lon2d[start_ij[0], start_ij[1]])
    g_latlon = (grid.lat2d[goal_ij[0], goal_ij[1]], grid.lon2d[goal_ij[0], goal_ij[1]])

    return PlanRouteResult(
        path_latlon=path_latlon,
        reachable=True,
        reason=None,
        expanded=res.expanded,
        start_ij=start_ij,
        goal_ij=goal_ij,
        snapped_start=s_latlon,
        snapped_goal=g_latlon,
        cost_build_params=cost_build_params,
    )





