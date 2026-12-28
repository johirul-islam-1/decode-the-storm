"""Decode the Storm — M1 (v1 Safe Core) Autonomous Fleet Controller.

Single standalone Python 3.9+ controller:
- Exact PhysicsTwin mirroring skyfleet.engine (movement, wind push, storm
  coupling/surges, NFZ penalties, and strict battery drain/crash rules).
- Wind-compensated heading + edge-of-circle targeting (23.5 hub / 18.5 drop).
- Analytical circle-tangent waypoints + 1-tick exact multi-angle steering
  with hard ACTIVE/imminent-WARNING NFZ rejection and storm-docking safety.
- True-point marginal sortie scoring (Value + SLA + Early + Efficiency),
  same-hub 2-order batching, pit-stop charging, blackout-aware RTB,
  deterministic pad-queue prediction, and passive recon scanning.
- Hard Safety Gate + Action Sanitizer guaranteeing 0 crashes, 0 NFZ, 0 invalid.
"""

from __future__ import annotations

import heapq
import itertools
import math
from typing import Any

from skyfleet.helpers import (
    CHARGE_RATE_PER_TICK,
    DELIVERY_RADIUS,
    DIST_DRAIN_COEFF,
    DRONE_SPECS,
    EARLY_BONUS_MAX,
    EFFICIENCY_HALF_SAT,
    HOVER_DRAIN,
    HUB_DOCK_RADIUS,
    NFZ_EXTRA_DRAIN,
    NFZ_SPEED_MULT,
    PERISHABLE_MIN_FRESHNESS,
    STORM_BATTERY_MULT,
    STORM_SPEED_MULT,
    STORM_WIND_COUPLING,
    WEIGHT_DRAIN_COEFF,
    WIND_DRIFT_FACTOR,
    WORK_WEIGHT_FLOOR,
    distance,
    in_nfz,
    in_storm,
    intersects_nfz,
    intersects_storm,
    segment_intersects_circle,
)

# ============================================================================
# 1. Configuration & Milestone Feature Flags
# ============================================================================

MAP_SIZE = 1000.0
PRIORITY_WEIGHTS: dict[str, float] = {"STANDARD": 1.0, "URGENT": 2.0, "CRITICAL": 4.0}

CFG: dict[str, Any] = {
    "ENABLE_BATCHING": True,
    "ENABLE_PITSTOP": True,
    "ENABLE_ENDGAME": True,         # M2-H4 NFZ-safe endgame horizon policy
    "ENDGAME_START_TICK": 200,
    "ENDGAME_STOP_TOPUP_TICK": 220,
    "ENABLE_RECON": True,
    "ENABLE_HUNGARIAN": True,       # M2-H3 global Hungarian matching + class affinity + deadhead curb
    "ENABLE_BITANGENT": True,       # M2-H5 exact 2D circle-bitangent visibility graph + Zermelo wind preview
    "ENABLE_BLACKOUT_EVAC": False,  # M2-H6
    "ENABLE_RELAY": False,          # M3
    "HUB_EDGE_DIST": 23.5,          # 1.5 inside HUB_DOCK_RADIUS (25.0)
    "DELIV_EDGE_DIST": 18.5,        # 1.5 inside DELIVERY_RADIUS (20.0)
    "PLAN_BATT_MARGIN": 7.5,        # Planning safety buffer
    "RTB_BATT_MARGIN": 6.5,         # In-flight Safety Gate RTB buffer
    "RTB_SAFETY_MULT": 1.08,        # Conservative multiplier on RTB rollout
    "STORM_HUB_EXTRA": 5.5,         # Buffer when storm threatens hub
    "STEP_CRASH_BUFFER": 0.15,      # Covers 3-dp rounding + float eps
    "NFZ_INFLATE": 6.0,
    "STORM_INFLATE": 8.0,
    "MAX_BATCH_SIZE": 4,
    "STORM_STEER_PENALTY": 220.0,
}

_STEER_DEGS = (0, 12, -12, 25, -25, 40, -40, 55, -55, 75, -75, 95, -95, 120, -120, 150, -150, 180)
_STEER_ROTATIONS: tuple[tuple[float, float], ...] = tuple(
    (math.cos(math.radians(a)), math.sin(math.radians(a))) for a in _STEER_DEGS
)


def clamp_coord(val: float) -> float:
    """Clamp finite coordinate cleanly into [0.0, 1000.0]."""
    if not math.isfinite(val) or val < 0.0:
        return 0.0
    return MAP_SIZE if val > MAP_SIZE else float(val)


def clamp01(val: float) -> float:
    """Clamp scalar into [0.0, 1.0]."""
    return 0.0 if val <= 0.0 else (1.0 if val >= 1.0 else val)


def _pt_in_t(x: float, y: float, circles: tuple[tuple[float, float, float, float], ...]) -> bool:
    """Fast squared-distance point-in-circle check over flat (cx, cy, r, r_sq) tuples."""
    for cx, cy, _r, r_sq in circles:
        dx = x - cx
        dy = y - cy
        if dx * dx + dy * dy <= r_sq:
            return True
    return False


def _seg_hits_t(
    x1: float, y1: float, x2: float, y2: float,
    circles: tuple[tuple[float, float, float, float], ...],
) -> bool:
    """AABB-culled exact squared-distance segment-circle test (zero sqrt/hypot)."""
    if not circles:
        return False
    min_x = x1 if x1 < x2 else x2
    max_x = x2 if x1 < x2 else x1
    min_y = y1 if y1 < y2 else y2
    max_y = y2 if y1 < y2 else y1
    dx = x2 - x1
    dy = y2 - y1
    seg_sq = dx * dx + dy * dy
    for cx, cy, r, r_sq in circles:
        if cx + r < min_x or cx - r > max_x or cy + r < min_y or cy - r > max_y:
            continue
        if seg_sq <= 1e-12:
            px = cx - x1
            py = cy - y1
            if px * px + py * py <= r_sq:
                return True
        else:
            t = ((cx - x1) * dx + (cy - y1) * dy) / seg_sq
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
            px = x1 + t * dx - cx
            py = y1 + t * dy - cy
            if px * px + py * py <= r_sq:
                return True
    return False


def _sim_move_t(
    x: float, y: float, tx: float, ty: float,
    max_speed: float, base_drain: float, payload_weight: float,
    wx: float, wy: float,
    storms_t: tuple[tuple[float, float, float, float], ...],
    nfzs_t: tuple[tuple[float, float, float, float], ...],
) -> tuple[float, float, float, float, bool, bool]:
    """Hot-loop flat-tuple exact mirror of SimulationEngine MOVE physics."""
    _hypot = math.hypot
    eff_speed = max_speed
    if storms_t and _pt_in_t(x, y, storms_t):
        eff_speed *= STORM_SPEED_MULT
    if nfzs_t and _pt_in_t(x, y, nfzs_t):
        eff_speed *= NFZ_SPEED_MULT
    dx = tx - x
    dy = ty - y
    d_tgt = _hypot(dx, dy)
    if d_tgt > 1e-6:
        step_len = d_tgt if d_tgt < eff_speed else eff_speed
        inv_d = step_len / d_tgt
        nx = x + dx * inv_d + wx
        ny = y + dy * inv_d + wy
    else:
        nx = x + wx
        ny = y + wy
    if nx < 0.0:
        nx = 0.0
    elif nx > MAP_SIZE:
        nx = MAP_SIZE
    if ny < 0.0:
        ny = 0.0
    elif ny > MAP_SIZE:
        ny = MAP_SIZE
    adist = _hypot(nx - x, ny - y)
    s_hit = _seg_hits_t(x, y, nx, ny, storms_t)
    n_hit = _seg_hits_t(x, y, nx, ny, nfzs_t)
    drain = (base_drain + DIST_DRAIN_COEFF * adist + WEIGHT_DRAIN_COEFF * payload_weight) * (
        STORM_BATTERY_MULT if s_hit else 1.0
    )
    if n_hit:
        drain += NFZ_EXTRA_DRAIN
    return nx, ny, adist, drain, s_hit, n_hit


class ForecastCache:
    """Per-tick precomputed flat-tuple wind/storm/NFZ forecast and recovery cache."""
    __slots__ = (
        "base_tick", "max_ticks", "winds_xy", "storms_t", "storms_eff_t",
        "storms_p5_t", "nfzs_p5_t", "active_nfzs_t", "all_nfzs_t", "hubs_t", "rec_cache", "wp_cache",
    )

    def __init__(
        self,
        base_tick: int,
        winds_seq: list[dict[str, float]],
        storms_seq: list[list[dict[str, Any]]],
        nfzs: list[dict[str, Any]],
        hubs: list[dict[str, Any]],
        max_ticks: int = 240,
    ) -> None:
        self.base_tick = base_tick
        self.max_ticks = max_ticks
        self.winds_xy: tuple[tuple[float, float], ...] = tuple(
            (WIND_DRIFT_FACTOR * w["vx"], WIND_DRIFT_FACTOR * w["vy"]) for w in winds_seq
        )
        st_list: list[tuple[tuple[float, float, float, float], ...]] = []
        se_list: list[tuple[tuple[float, float, float, float], ...]] = []
        for s_frame in storms_seq:
            st_list.append(tuple((s["x"], s["y"], s["radius"], s["radius"] * s["radius"]) for s in s_frame))
            se_row: list[tuple[float, float, float, float]] = []
            for s in s_frame:
                er = max(s["radius"], s.get("target_radius", s["radius"])) if s.get("surge_status") != "CALM" else s["radius"]
                se_row.append((s["x"], s["y"], er, er * er))
            se_list.append(tuple(se_row))
        self.storms_t = tuple(st_list)
        self.storms_eff_t = tuple(se_list)
        self.storms_p5_t: tuple[tuple[float, float, float, float], ...] = tuple(
            (cx, cy, er + 5.0, (er + 5.0) * (er + 5.0)) for cx, cy, er, _ in (se_list[0] if se_list else ())
        )
        self.nfzs_p5_t: tuple[tuple[float, float, float, float], ...] = tuple(
            (z["x"], z["y"], z["radius"] + 5.0, (z["radius"] + 5.0) * (z["radius"] + 5.0))
            for z in nfzs
            if z["status"] == "ACTIVE" or z["start_tick"] <= base_tick + 15
        )

        # Precompute active NFZ tuples for dt = 0..45 once per tick
        nfz_by_dt: list[tuple[tuple[float, float, float, float], ...]] = []
        for dt in range(46):
            t_cur = base_tick + dt
            nfz_by_dt.append(tuple(
                (z["x"], z["y"], z["radius"], z["radius"] * z["radius"])
                for z in nfzs if z["start_tick"] <= t_cur <= z["end_tick"]
            ))
        self.active_nfzs_t = tuple(nfz_by_dt)
        self.all_nfzs_t: tuple[tuple[float, float, float, int, int], ...] = tuple(
            (z["x"], z["y"], z["radius"], z["start_tick"], z["end_tick"]) for z in nfzs
        )
        self.hubs_t: tuple[tuple[float, float], ...] = tuple((h["x"], h["y"]) for h in hubs)
        self.rec_cache: dict[tuple[Any, ...], tuple[dict[str, Any], LegResult]] = {}
        self.wp_cache: dict[tuple[Any, ...], tuple[float, float, str | None]] = {}


# ============================================================================
# 2. Lightweight Data Structures (Python 3.9+ __slots__)
# ============================================================================

class LegResult:
    """Simulated or estimated flight leg summary."""
    __slots__ = ("ticks", "battery", "end_x", "end_y", "storm_ticks", "nfz_hits", "reached")

    def __init__(self, ticks: int, battery: float, end_x: float, end_y: float,
                 storm_ticks: int, nfz_hits: int, reached: bool) -> None:
        self.ticks = ticks
        self.battery = battery
        self.end_x = end_x
        self.end_y = end_y
        self.storm_ticks = storm_ticks
        self.nfz_hits = nfz_hits
        self.reached = reached


class SortiePlan:
    """Candidate dispatch plan for one drone."""
    __slots__ = ("hub_id", "order_ids", "pitstop_hub_id", "recovery_hub_id",
                 "req_battery", "total_ticks", "total_battery", "score_rate",
                 "total_pts", "eff_time", "ontime_count", "label")

    def __init__(self, hub_id: str, order_ids: list[str], pitstop_hub_id: str | None,
                 recovery_hub_id: str, req_battery: float, total_ticks: int,
                 total_battery: float, score_rate: float, label: str = "sortie",
                 ontime_count: int = 0, total_pts: float = 0.0, eff_time: float = 1.0) -> None:
        self.hub_id = hub_id
        self.order_ids = order_ids
        self.pitstop_hub_id = pitstop_hub_id
        self.recovery_hub_id = recovery_hub_id
        self.req_battery = req_battery
        self.total_ticks = total_ticks
        self.total_battery = total_battery
        self.score_rate = score_rate
        self.total_pts = total_pts
        self.eff_time = eff_time
        self.ontime_count = ontime_count
        self.label = label


# ============================================================================
# 3. Exact Physics Twin & 20-Tick Hazard Forecaster
# ============================================================================

class PhysicsTwin:
    """Exact mirror of skyfleet.engine movement, storm, NFZ, and battery rules."""

    @staticmethod
    def sim_move_step(
        x: float, y: float, tx: float, ty: float, drone_class: str, payload_weight: float,
        wind: dict[str, float], storms: list[dict[str, Any]], active_nfzs: list[dict[str, Any]],
    ) -> tuple[float, float, float, float, bool, bool]:
        """Simulate one exact MOVE tick matching SimulationEngine.step()."""
        spec = DRONE_SPECS[drone_class]
        eff_speed = (
            spec["max_speed"]
            * (STORM_SPEED_MULT if in_storm(x, y, storms) else 1.0)
            * (NFZ_SPEED_MULT if in_nfz(x, y, active_nfzs) else 1.0)
        )
        dx, dy = tx - x, ty - y
        dist_to_target = math.hypot(dx, dy)
        wx, wy = WIND_DRIFT_FACTOR * wind["vx"], WIND_DRIFT_FACTOR * wind["vy"]
        if dist_to_target > 1e-6:
            step_len = min(dist_to_target, eff_speed)
            move_dx = (dx / dist_to_target) * step_len + wx
            move_dy = (dy / dist_to_target) * step_len + wy
        else:
            move_dx, move_dy = wx, wy

        nx, ny = clamp_coord(x + move_dx), clamp_coord(y + move_dy)
        actual_dist = math.hypot(nx - x, ny - y)
        storm_hit = intersects_storm(x, y, nx, ny, storms)
        nfz_hit = intersects_nfz(x, y, nx, ny, active_nfzs)
        mult = STORM_BATTERY_MULT if storm_hit else 1.0
        drain = (spec["base_drain"] + DIST_DRAIN_COEFF * actual_dist + WEIGHT_DRAIN_COEFF * payload_weight) * mult
        if nfz_hit:
            drain += NFZ_EXTRA_DRAIN
        return nx, ny, actual_dist, drain, storm_hit, nfz_hit

    @staticmethod
    def sim_deliver_drain(x: float, y: float, hubs: list[dict[str, Any]],
                          storms: list[dict[str, Any]], active_nfzs: list[dict[str, Any]]) -> tuple[float, bool]:
        """Exact battery drain and NFZ flag for a DELIVER action at (x, y)."""
        if any(distance(x, y, h["x"], h["y"]) <= HUB_DOCK_RADIUS for h in hubs):
            return 0.0, False
        drain = 0.3 * (STORM_BATTERY_MULT if in_storm(x, y, storms) else 1.0)
        nfz_hit = in_nfz(x, y, active_nfzs)
        return (drain + NFZ_EXTRA_DRAIN, True) if nfz_hit else (drain, False)

    @staticmethod
    def sim_hover_drain(x: float, y: float, hubs: list[dict[str, Any]],
                        storms: list[dict[str, Any]], active_nfzs: list[dict[str, Any]]) -> tuple[float, bool]:
        """Exact battery drain and NFZ flag for IDLE/HOVER at (x, y)."""
        if any(distance(x, y, h["x"], h["y"]) <= HUB_DOCK_RADIUS for h in hubs):
            return 0.0, False
        drain = HOVER_DRAIN * (STORM_BATTERY_MULT if in_storm(x, y, storms) else 1.0)
        nfz_hit = in_nfz(x, y, active_nfzs)
        return (drain + NFZ_EXTRA_DRAIN, True) if nfz_hit else (drain, False)

    @staticmethod
    def wind_at(target_tick: int, wind_now: dict[str, float],
                wind_forecast: list[dict[str, Any]]) -> dict[str, float]:
        """Return known wind vector at target_tick from current wind + forecast."""
        vx, vy = wind_now["vx"], wind_now["vy"]
        for entry in wind_forecast:
            if entry["tick"] <= target_tick:
                vx, vy = entry["vx"], entry["vy"]
            else:
                break
        return {"vx": vx, "vy": vy}

    @staticmethod
    def advance_storms_once(storms: list[dict[str, Any]], wind_next: dict[str, float],
                            next_tick: int, first_warn_ticks: dict[str, int]) -> list[dict[str, Any]]:
        """Advance storms 1 tick with wind coupling, wall reflection, and conservative surge."""
        out: list[dict[str, Any]] = []
        wvx, wvy = STORM_WIND_COUPLING * wind_next["vx"], STORM_WIND_COUPLING * wind_next["vy"]
        for s in storms:
            vx, vy = s["vx"], s["vy"]
            nx, ny = s["x"] + vx + wvx, s["y"] + vy + wvy
            if nx < 0.0:
                nx = -nx
                if vx < 0.0:
                    vx = -vx
            elif nx > MAP_SIZE:
                nx = 2.0 * MAP_SIZE - nx
                if vx > 0.0:
                    vx = -vx
            if ny < 0.0:
                ny = -ny
                if vy < 0.0:
                    vy = -vy
            elif ny > MAP_SIZE:
                ny = 2.0 * MAP_SIZE - ny
                if vy > 0.0:
                    vy = -vy
            nx, ny = clamp_coord(nx), clamp_coord(ny)

            rad = s["radius"]
            base_r = s.get("base_radius", rad)
            target_r = s.get("target_radius", rad)
            surge_status = s.get("surge_status", "CALM")
            if surge_status == "SURGE":
                rad = max(rad, target_r)
            elif surge_status == "WARNING":
                est_start = first_warn_ticks.get(s["id"], next_tick) + 10
                if next_tick >= est_start:
                    rad = max(rad, base_r + (target_r - base_r) * clamp01((next_tick - est_start) / 5.0))
            out.append({
                "id": s["id"], "x": nx, "y": ny, "vx": vx, "vy": vy,
                "radius": rad, "base_radius": base_r, "target_radius": target_r, "surge_status": surge_status,
            })
        return out

    @classmethod
    def precompute_forecast(
        cls, tick: int, wind_now: dict[str, float], wind_forecast: list[dict[str, Any]],
        storms_now: list[dict[str, Any]], first_warn_ticks: dict[str, int], horizon: int = 20,
    ) -> tuple[list[dict[str, float]], list[list[dict[str, Any]]]]:
        """Precompute wind[0..horizon] and storms[0..horizon] once per tick."""
        winds: list[dict[str, float]] = [wind_now]
        storms_seq: list[list[dict[str, Any]]] = [storms_now]
        cur_s = storms_now
        for dt in range(1, horizon + 1):
            w = cls.wind_at(tick + dt, wind_now, wind_forecast)
            winds.append(w)
            cur_s = cls.advance_storms_once(cur_s, w, tick + dt, first_warn_ticks)
            storms_seq.append(cur_s)
        return winds, storms_seq

    @staticmethod
    def edge_target(sx: float, sy: float, gx: float, gy: float, edge_dist: float) -> tuple[float, float]:
        """Return closest point on circle of radius edge_dist around (gx, gy)."""
        dx, dy = gx - sx, gy - sy
        d = math.hypot(dx, dy)
        if d <= edge_dist:
            return sx, sy
        scale = (d - edge_dist) / d
        return clamp_coord(sx + dx * scale), clamp_coord(sy + dy * scale)

    @staticmethod
    def safe_hub_target(
        sx: float, sy: float, hx: float, hy: float, nfzs: list[dict[str, Any]], tick: int,
    ) -> tuple[float, float]:
        """Edge target on hub dock ring shifted away from any active/imminent NFZ overlapping the hub."""
        ex, ey = PhysicsTwin.edge_target(sx, sy, hx, hy, CFG["HUB_EDGE_DIST"])
        for z in nfzs:
            if z["start_tick"] <= tick + 16 and tick <= z["end_tick"]:
                if distance(ex, ey, z["x"], z["y"]) <= z["radius"] + 2.0:
                    dx, dy = hx - z["x"], hy - z["y"]
                    d = math.hypot(dx, dy)
                    if d > 1e-6:
                        ux, uy = dx / d, dy / d
                        r_edge = max(CFG["HUB_EDGE_DIST"], HUB_DOCK_RADIUS - 0.8)
                        cand_x = clamp_coord(hx + r_edge * ux)
                        cand_y = clamp_coord(hy + r_edge * uy)
                        if distance(cand_x, cand_y, z["x"], z["y"]) > z["radius"] + 1.5:
                            return cand_x, cand_y
        return ex, ey

    @staticmethod
    def wind_compensated_aim(sx: float, sy: float, gx: float, gy: float,
                             eff_speed: float, wind: dict[str, float]) -> tuple[float, float]:
        """Compute optimal wind-compensated MOVE target clamped to [0, 1000]."""
        wx, wy = WIND_DRIFT_FACTOR * wind["vx"], WIND_DRIFT_FACTOR * wind["vy"]
        vx, vy = gx - (sx + wx), gy - (sy + wy)
        vlen = math.hypot(vx, vy)
        if vlen <= 1e-6:
            return clamp_coord(sx), clamp_coord(sy)
        if vlen <= eff_speed:
            return clamp_coord(sx + vx), clamp_coord(sy + vy)

        dx, dy = gx - sx, gy - sy
        d = math.hypot(dx, dy)
        if d > 1e-6:
            ux, uy = dx / d, dy / d
            w_par = wx * ux + wy * uy
            w_px, w_py = wx - w_par * ux, wy - w_par * uy
            w_perp_sq = w_px * w_px + w_py * w_py
            if w_perp_sq < (0.85 * eff_speed) * (0.85 * eff_speed):
                v_par = math.sqrt(eff_speed * eff_speed - w_perp_sq)
                return clamp_coord(sx + ux * v_par - w_px), clamp_coord(sy + uy * v_par - w_py)

        scale = eff_speed / vlen
        return clamp_coord(sx + vx * scale), clamp_coord(sy + vy * scale)


# ============================================================================
# 4. Navigator (Fast Analytical Estimator + Tangent Waypoints + 1-Tick Steer)
# ============================================================================

class Navigator:
    """Obstacle-aware continuous 2D navigation with exact 1-tick safety."""

    @staticmethod
    def fast_estimate_leg(
        sx: float, sy: float, gx: float, gy: float, stop_radius: float, drone_class: str,
        payload_weight: float, wind: dict[str, float], storms: list[dict[str, Any]],
        nfzs: list[dict[str, Any]], tick: int, fcache: ForecastCache | None = None,
    ) -> LegResult:
        """O(1) flat-tuple wind- and hazard-aware leg estimate with AABB broad-phase culling."""
        _hypot = math.hypot
        dx_g, dy_g = gx - sx, gy - sy
        d_g = _hypot(dx_g, dy_g)
        if d_g <= stop_radius:
            return LegResult(0, 0.0, sx, sy, 0, 0, True)
        spec = DRONE_SPECS[drone_class]
        edge_r = stop_radius - 1.5 if stop_radius > 1.5 else 0.0
        if d_g <= edge_r:
            ex, ey = sx, sy
            d = 0.0
        else:
            sc_e = (d_g - edge_r) / d_g
            ex = sx + dx_g * sc_e
            ey = sy + dy_g * sc_e
            ex = 0.0 if ex < 0.0 else (MAP_SIZE if ex > MAP_SIZE else ex)
            ey = 0.0 if ey < 0.0 else (MAP_SIZE if ey > MAP_SIZE else ey)
            d = _hypot(ex - sx, ey - sy)
        inv_d = 1.0 / d if d > 1e-6 else 0.0
        ux, uy = (ex - sx) * inv_d, (ey - sy) * inv_d
        if fcache is not None:
            wx, wy = fcache.winds_xy[0]
            w_along = wx * ux + wy * uy
            detour = 1.25 if (fcache.nfzs_p5_t and _seg_hits_t(sx, sy, ex, ey, fcache.nfzs_p5_t)) else 1.0
            storm_hit = bool(fcache.storms_p5_t and _seg_hits_t(sx, sy, ex, ey, fcache.storms_p5_t))
            goal_in_storm = False
            if storm_hit:
                for scx, scy, sr, _ in fcache.storms_eff_t[0]:
                    if (gx - scx) * (gx - scx) + (gy - scy) * (gy - scy) <= (sr + 10.0) * (sr + 10.0):
                        goal_in_storm = True
                        break
                if not goal_in_storm and detour < 1.18:
                    detour = 1.18
        else:
            w_along = WIND_DRIFT_FACTOR * (wind["vx"] * ux + wind["vy"] * uy)
            detour = 1.0
            for z in nfzs:
                if (z["status"] == "ACTIVE" or z["start_tick"] <= tick + 15) and segment_intersects_circle(sx, sy, ex, ey, z["x"], z["y"], z["radius"] + 5.0):
                    detour = 1.25
                    break
            storm_hit = False
            goal_in_storm = False
            for s in storms:
                r_eff = max(s["radius"], s.get("target_radius", s["radius"])) if s.get("surge_status") != "CALM" else s["radius"]
                if segment_intersects_circle(sx, sy, ex, ey, s["x"], s["y"], r_eff + 5.0):
                    storm_hit = True
                    if _hypot(gx - s["x"], gy - s["y"]) <= r_eff + 10.0:
                        goal_in_storm = True
                    elif detour < 1.18:
                        detour = 1.18

        d_eff = d * detour
        spd_eff = spec["max_speed"] + w_along
        if spd_eff < 6.0:
            spd_eff = 6.0
        ticks = int(math.ceil(d_eff / spd_eff))
        if ticks < 1:
            ticks = 1
        batt = ticks * (spec["base_drain"] + WEIGHT_DRAIN_COEFF * payload_weight) + DIST_DRAIN_COEFF * d_eff
        if storm_hit and goal_in_storm:
            batt *= 1.35
            ticks += 1
        return LegResult(ticks, batt, ex, ey, 1 if storm_hit else 0, 0, True)

    @staticmethod
    def _blocking_circles_t(
        sx: float, sy: float, gx: float, gy: float,
        storms_eff_t: tuple[tuple[float, float, float, float], ...],
        all_nfzs_t: tuple[tuple[float, float, float, int, int], ...],
        t_cur: int, avoid_storms: bool, step_len: float = 24.0,
    ) -> list[tuple[float, float, float, float, bool]]:
        """Return blocking obstacles as (cx, cy, r_chord, r_raw, is_nfz)."""
        blockers: list[tuple[float, float, float, float, bool]] = []
        half_step = 0.5 * step_len
        st_inf = CFG["STORM_INFLATE"]
        for zx, zy, zr, zst, zen in all_nfzs_t:
            if t_cur > zen:
                continue
            is_act = zst <= t_cur
            if is_act or zst <= t_cur + 12:
                r_chord = math.hypot(zr + 2.0, half_step)
                if _seg_hits_t(sx, sy, gx, gy, ((zx, zy, r_chord, r_chord * r_chord),)):
                    if not is_act and (gx - zx) * (gx - zx) + (gy - zy) * (gy - zy) <= zr * zr:
                        continue
                    blockers.append((zx, zy, r_chord, zr, True))
        if avoid_storms and storms_eff_t:
            for cx, cy, r_eff, _ in storms_eff_t:
                r_chord = math.hypot(r_eff + 2.0, half_step)
                r_use = max(r_chord, r_eff + st_inf)
                if _seg_hits_t(sx, sy, gx, gy, ((cx, cy, r_use, r_use * r_use),)):
                    lim_sq = (r_eff + 2.0) * (r_eff + 2.0)
                    if (sx - cx) * (sx - cx) + (sy - cy) * (sy - cy) <= lim_sq:
                        continue
                    if (gx - cx) * (gx - cx) + (gy - cy) * (gy - cy) <= lim_sq:
                        continue
                    blockers.append((cx, cy, r_use, r_eff, False))
        return blockers

    @staticmethod
    def _bitangent_shortest_wp(
        sx: float, sy: float, gx: float, gy: float,
        circles: list[tuple[float, float, float, float, bool]],
        storms_t: tuple[tuple[float, float, float, float], ...],
        active_nfzs_t: tuple[tuple[float, float, float, float], ...],
        step_len: float,
    ) -> tuple[float, float] | None:
        """Closed-form 2D circle-bitangent visibility graph + arc Dijkstra (<=4 circles)."""
        _hypot = math.hypot
        _acos = math.acos
        _atan2 = math.atan2
        _cos = math.cos
        _sin = math.sin
        _pi = math.pi
        _twopi = 2.0 * _pi

        c_list = circles[:4]
        nc = len(c_list)
        # Nodes: (x, y, circle_idx or -1, angle)
        nodes: list[tuple[float, float, int, float]] = [(sx, sy, -1, 0.0), (gx, gy, -1, 0.0)]
        edges_raw: list[tuple[int, int]] = []
        circ_nodes: list[list[tuple[float, int]]] = [[] for _ in range(nc)]

        def _valid_pt(px: float, py: float, own_c: int, own_c2: int = -1) -> bool:
            if px < 2.0 or px > 998.0 or py < 2.0 or py > 998.0:
                return False
            for idx_c, (ccx, ccy, crc, _crraw, _infz) in enumerate(c_list):
                if idx_c == own_c or idx_c == own_c2:
                    continue
                lim = crc - 0.8
                if (px - ccx) * (px - ccx) + (py - ccy) * (py - ccy) < lim * lim:
                    return False
            for zx, zy, zr, _ in active_nfzs_t:
                lim = zr + 1.5
                if (px - zx) * (px - zx) + (py - zy) * (py - zy) < lim * lim:
                    return False
            return True

        def _add_node(px: float, py: float, c_idx: int, ang: float, other_c: int = -1) -> int:
            if not _valid_pt(px, py, c_idx, other_c):
                return -1
            nid = len(nodes)
            nodes.append((px, py, c_idx, ang))
            if c_idx >= 0:
                circ_nodes[c_idx].append((ang % _twopi, nid))
            if other_c >= 0:
                ocx, ocy = c_list[other_c][0], c_list[other_c][1]
                circ_nodes[other_c].append((_atan2(py - ocy, px - ocx) % _twopi, nid))
            return nid

        # 1. Point-to-circle tangents from S (0) and G (1)
        for p_idx, (px, py) in ((0, (sx, sy)), (1, (gx, gy))):
            for ci, (cx, cy, rc, _rr, _is_n) in enumerate(c_list):
                dx, dy = px - cx, py - cy
                d = _hypot(dx, dy)
                if d <= rc + 1e-3:
                    # Inside circle: radial escape onto boundary
                    if d > 1e-6:
                        ux, uy = dx / d, dy / d
                    else:
                        ux, uy = 1.0, 0.0
                    ang = _atan2(uy, ux)
                    nid = _add_node(cx + (rc + 1.0) * ux, cy + (rc + 1.0) * uy, ci, ang)
                    if nid >= 0:
                        edges_raw.append((p_idx, nid))
                    continue
                ratio = rc / d
                if ratio > 1.0:
                    ratio = 1.0
                elif ratio < -1.0:
                    ratio = -1.0
                alpha = _acos(ratio)
                base = _atan2(dy, dx)
                for sgn in (1.0, -1.0):
                    ang = base + sgn * alpha
                    tx, ty = cx + rc * _cos(ang), cy + rc * _sin(ang)
                    nid = _add_node(tx, ty, ci, ang)
                    if nid >= 0:
                        edges_raw.append((p_idx, nid))

        # 2. Circle-to-circle external/internal bitangents & overlap intersection nodes
        for i in range(nc):
            x1, y1, r1, _rr1, _n1 = c_list[i]
            for j in range(i + 1, nc):
                x2, y2, r2, _rr2, _n2 = c_list[j]
                dx, dy = x2 - x1, y2 - y1
                d = _hypot(dx, dy)
                if d < 1e-4:
                    continue
                base = _atan2(dy, dx)
                # External bitangents
                if d > abs(r1 - r2) + 1e-3:
                    val = (r1 - r2) / d
                    val = -1.0 if val < -1.0 else (1.0 if val > 1.0 else val)
                    beta = _acos(val)
                    for sgn in (1.0, -1.0):
                        ang = base + sgn * beta
                        ca, sa = _cos(ang), _sin(ang)
                        u = _add_node(x1 + r1 * ca, y1 + r1 * sa, i, ang)
                        v = _add_node(x2 + r2 * ca, y2 + r2 * sa, j, ang)
                        if u >= 0 and v >= 0:
                            edges_raw.append((u, v))
                # Internal bitangents
                if d > r1 + r2 + 1e-3:
                    val = (r1 + r2) / d
                    val = -1.0 if val < -1.0 else (1.0 if val > 1.0 else val)
                    beta = _acos(val)
                    for sgn in (1.0, -1.0):
                        ang1 = base + sgn * beta
                        ang2 = ang1 + _pi
                        u = _add_node(x1 + r1 * _cos(ang1), y1 + r1 * _sin(ang1), i, ang1)
                        v = _add_node(x2 + r2 * _cos(ang2), y2 + r2 * _sin(ang2), j, ang2)
                        if u >= 0 and v >= 0:
                            edges_raw.append((u, v))
                # Overlapping circles: outer union intersection points
                elif abs(r1 - r2) < d < r1 + r2:
                    a = (r1 * r1 - r2 * r2 + d * d) / (2.0 * d)
                    h_sq = r1 * r1 - a * a
                    if h_sq > 1e-6:
                        h = math.sqrt(h_sq)
                        mx = x1 + a * dx / d
                        my = y1 + a * dy / d
                        rx, ry = -dy * h / d, dx * h / d
                        for sgn in (1.0, -1.0):
                            ix, iy = mx + sgn * rx, my + sgn * ry
                            ang_i = _atan2(iy - y1, ix - x1)
                            _add_node(ix, iy, i, ang_i, other_c=j)

        n_tot = len(nodes)
        adj: list[list[tuple[int, float]]] = [[] for _ in range(n_tot)]
        # Build obstacle tuples for straight-segment clearance check (slightly shrunk to avoid tangent touch FP noise)
        obs_clear = tuple((ccx, ccy, max(1.0, crc - 1.2), max(1.0, crc - 1.2) ** 2) for ccx, ccy, crc, _rr, _infz in c_list)
        nfz_clear = tuple((zx, zy, max(1.0, zr + 0.5), max(1.0, zr + 0.5) ** 2) for zx, zy, zr, _ in active_nfzs_t)

        for u, v in edges_raw:
            ux, uy = nodes[u][0], nodes[u][1]
            vx, vy = nodes[v][0], nodes[v][1]
            if _seg_hits_t(ux, uy, vx, vy, obs_clear):
                continue
            if nfz_clear and _seg_hits_t(ux, uy, vx, vy, nfz_clear):
                continue
            w = _hypot(vx - ux, vy - uy)
            if storms_t and _seg_hits_t(ux, uy, vx, vy, storms_t):
                w += 110.0
            adj[u].append((v, w))
            adj[v].append((u, w))

        # 3. Arc edges around each circle
        for ci, (cx, cy, rc, _rr, _infz) in enumerate(c_list):
            pts = circ_nodes[ci]
            if len(pts) < 2:
                continue
            pts.sort(key=lambda pair: (pair[0], pair[1]))
            k_pts = len(pts)
            for k in range(k_pts):
                a1, u = pts[k]
                a2, v = pts[(k + 1) % k_pts]
                da = (a2 - a1) % _twopi
                if da <= 1e-6 or u == v:
                    continue
                mid_a = a1 + 0.5 * da
                mx, my = cx + rc * _cos(mid_a), cy + rc * _sin(mid_a)
                if not _valid_pt(mx, my, ci):
                    continue
                arc_len = rc * da
                adj[u].append((v, arc_len))
                adj[v].append((u, arc_len))

        # 4. Tiny Dijkstra S(0) -> G(1)
        dist = [1e18] * n_tot
        parent = [-1] * n_tot
        dist[0] = 0.0
        pq: list[tuple[float, int]] = [(0.0, 0)]
        while pq:
            du, u = heapq.heappop(pq)
            if du > dist[u]:
                continue
            if u == 1:
                break
            for v, w in adj[u]:
                nd = du + w
                if nd < dist[v]:
                    dist[v] = nd
                    parent[v] = u
                    heapq.heappush(pq, (nd, v))

        if dist[1] >= 1e17:
            return None

        # Reconstruct path and pick first meaningful waypoint ahead of S
        path: list[int] = []
        cur = 1
        while cur != -1:
            path.append(cur)
            cur = parent[cur]
        path.reverse()
        for idx in range(1, len(path)):
            nid = path[idx]
            wx, wy = nodes[nid][0], nodes[nid][1]
            if _hypot(wx - sx, wy - sy) >= min(10.0, 0.45 * step_len) or idx == len(path) - 1:
                return wx, wy
        return nodes[path[-1]][0], nodes[path[-1]][1]

    @classmethod
    def choose_waypoint_t(
        cls, sx: float, sy: float, gx: float, gy: float,
        storms_t: tuple[tuple[float, float, float, float], ...],
        storms_eff_t: tuple[tuple[float, float, float, float], ...],
        active_nfzs_t: tuple[tuple[float, float, float, float], ...],
        all_nfzs_t: tuple[tuple[float, float, float, int, int], ...],
        t_cur: int, avoid_storms: bool = True, step_len: float = 24.0,
        wp_cache: dict[tuple[Any, ...], tuple[float, float, str | None]] | None = None,
    ) -> tuple[float, float, str | None]:
        """Exact 2D circle-bitangent visibility waypoint around blocking NFZs/storms (memoized per decide tick)."""
        if wp_cache is not None:
            wkey = (sx, sy, gx, gy, t_cur, avoid_storms, step_len)
            hit = wp_cache.get(wkey)
            if hit is None:
                hit = cls._choose_waypoint_uncached(sx, sy, gx, gy, storms_t, storms_eff_t, active_nfzs_t, all_nfzs_t, t_cur, avoid_storms, step_len)
                wp_cache[wkey] = hit
            return hit
        return cls._choose_waypoint_uncached(sx, sy, gx, gy, storms_t, storms_eff_t, active_nfzs_t, all_nfzs_t, t_cur, avoid_storms, step_len)

    @classmethod
    def _choose_waypoint_uncached(
        cls, sx: float, sy: float, gx: float, gy: float,
        storms_t: tuple[tuple[float, float, float, float], ...],
        storms_eff_t: tuple[tuple[float, float, float, float], ...],
        active_nfzs_t: tuple[tuple[float, float, float, float], ...],
        all_nfzs_t: tuple[tuple[float, float, float, int, int], ...],
        t_cur: int, avoid_storms: bool, step_len: float,
    ) -> tuple[float, float, str | None]:
        blockers = cls._blocking_circles_t(sx, sy, gx, gy, storms_eff_t, all_nfzs_t, t_cur, avoid_storms, step_len)
        if not blockers:
            return gx, gy, None
        blockers.sort(key=lambda c: (0 if c[4] else 1, (sx - c[0]) * (sx - c[0]) + (sy - c[1]) * (sy - c[1])))
        reason = "nfz_detour" if blockers[0][4] else "storm_avoid"

        if CFG["ENABLE_BITANGENT"]:
            wp = cls._bitangent_shortest_wp(sx, sy, gx, gy, blockers, storms_t, active_nfzs_t, step_len)
            if wp is not None:
                return wp[0], wp[1], reason
            # Pinched corridor fallback: relax storm circles and solve NFZ-only visibility graph
            nfz_only = [b for b in blockers if b[4]]
            if nfz_only and len(nfz_only) < len(blockers):
                wp2 = cls._bitangent_shortest_wp(sx, sy, gx, gy, nfz_only, (), active_nfzs_t, step_len)
                if wp2 is not None:
                    return wp2[0], wp2[1], "nfz_detour"

        # Safe radial/perpendicular fallback if all arcs are pinched against boundary
        _hypot = math.hypot
        cx, cy, r_inf, _rr, _is_n = blockers[0]
        dx, dy = gx - sx, gy - sy
        d = _hypot(dx, dy)
        if d <= 1e-6:
            return gx, gy, None
        ux, uy = dx / d, dy / d
        px, py = -uy, ux
        best_wp: tuple[float, float] | None = None
        best_cost = 1e18
        offset = r_inf + 10.0
        for sign in (1.0, -1.0):
            wx, wy = cx + sign * px * offset, cy + sign * py * offset
            if wx < 2.0 or wx > 998.0 or wy < 2.0 or wy > 998.0:
                continue
            if _pt_in_t(wx, wy, active_nfzs_t):
                continue
            c = _hypot(wx - sx, wy - sy) + _hypot(gx - wx, gy - wy)
            if c < best_cost:
                best_cost, best_wp = c, (wx, wy)
        return (best_wp[0], best_wp[1], reason) if best_wp is not None else (gx, gy, reason)

    @staticmethod
    def zermelo_preview_aim(
        sx: float, sy: float, gx: float, gy: float, eff_speed: float,
        winds_xy: tuple[tuple[float, float], ...], wind_now: dict[str, float],
        start_idx: int = 0,
    ) -> tuple[float, float]:
        """Multi-tick Zermelo net-wind preview heading in open airspace (falls back to 1-tick crabbing)."""
        _hypot = math.hypot
        n_w = len(winds_xy)
        if not CFG["ENABLE_BITANGENT"] or start_idx >= n_w - 1 or eff_speed <= 1e-6:
            return PhysicsTwin.wind_compensated_aim(sx, sy, gx, gy, eff_speed, wind_now)
        wx_acc = 0.0
        wy_acc = 0.0
        max_k = min(14, n_w - start_idx)
        for k in range(1, max_k + 1):
            w_t = winds_xy[start_idx + k - 1]
            wx_acc += w_t[0]
            wy_acc += w_t[1]
            rx = gx - (sx + wx_acc)
            ry = gy - (sy + wy_acc)
            rlen = _hypot(rx, ry)
            if rlen <= k * eff_speed + 1e-6:
                if k == 1 or rlen <= 1e-6:
                    return PhysicsTwin.wind_compensated_aim(sx, sy, gx, gy, eff_speed, wind_now)
                ax = sx + (rx / rlen) * eff_speed
                ay = sy + (ry / rlen) * eff_speed
                return clamp_coord(ax), clamp_coord(ay)
        # Goal beyond 14-tick preview: align along net 14-tick wind-compensated vector
        rx = gx - (sx + wx_acc)
        ry = gy - (sy + wy_acc)
        rlen = _hypot(rx, ry)
        if rlen <= 1e-6:
            return PhysicsTwin.wind_compensated_aim(sx, sy, gx, gy, eff_speed, wind_now)
        ax = sx + (rx / rlen) * eff_speed
        ay = sy + (ry / rlen) * eff_speed
        return clamp_coord(ax), clamp_coord(ay)

    @classmethod
    def steer_one_tick(
        cls, drone: dict[str, Any], gx: float, gy: float, wind: dict[str, float],
        storms: list[dict[str, Any]], nfzs: list[dict[str, Any]], hubs: list[dict[str, Any]],
        tick: int, avoid_storms: bool = True, allow_goal_storm: bool = False,
        fcache: ForecastCache | None = None,
    ) -> tuple[float, float, float, float, float, bool, bool, str | None]:
        """Choose safest, fastest 1-tick MOVE aim toward (gx, gy)."""
        _hypot = math.hypot
        sx, sy = drone["x"], drone["y"]
        dclass, pw = drone["drone_class"], drone["payload_weight"]
        spec = DRONE_SPECS[dclass]
        max_spd, base_dr = spec["max_speed"], spec["base_drain"]

        if fcache is not None:
            wx, wy = fcache.winds_xy[0]
            storms_t = fcache.storms_t[0]
            storms_eff_t = fcache.storms_eff_t[0]
            active_nfzs_t = fcache.active_nfzs_t[0]
            next_nfzs_t = fcache.active_nfzs_t[1]
            all_nfzs_t = fcache.all_nfzs_t
            hubs_t = fcache.hubs_t
        else:
            wx, wy = WIND_DRIFT_FACTOR * wind["vx"], WIND_DRIFT_FACTOR * wind["vy"]
            storms_t = tuple((s["x"], s["y"], s["radius"], s["radius"] * s["radius"]) for s in storms)
            storms_eff_t = tuple(
                (s["x"], s["y"], max(s["radius"], s.get("target_radius", s["radius"])), 0.0)
                if s.get("surge_status") != "CALM" else (s["x"], s["y"], s["radius"], 0.0)
                for s in storms
            )
            active_nfzs_t = tuple((z["x"], z["y"], z["radius"], z["radius"] * z["radius"]) for z in nfzs if z["status"] == "ACTIVE")
            next_nfzs_t = tuple((z["x"], z["y"], z["radius"], z["radius"] * z["radius"]) for z in nfzs if z["start_tick"] <= tick + 1 <= z["end_tick"])
            all_nfzs_t = tuple((z["x"], z["y"], z["radius"], z["start_tick"], z["end_tick"]) for z in nfzs)
            hubs_t = tuple((h["x"], h["y"]) for h in hubs)

        goal_in_storm = _pt_in_t(gx, gy, storms_t)
        eff_avoid_storms = avoid_storms and not (allow_goal_storm and goal_in_storm)
        wp_x, wp_y, reason = cls.choose_waypoint_t(sx, sy, gx, gy, storms_t, storms_eff_t, active_nfzs_t, all_nfzs_t, tick, eff_avoid_storms, max_spd, fcache.wp_cache if fcache is not None else None)

        storm_start = _pt_in_t(sx, sy, storms_t)
        nfz_start = _pt_in_t(sx, sy, active_nfzs_t)
        eff_speed = max_spd * (STORM_SPEED_MULT if storm_start else 1.0) * (NFZ_SPEED_MULT if nfz_start else 1.0)
        near_obs = storm_start or nfz_start or reason is not None
        if not near_obs:
            for zx, zy, zr, zst, zen in all_nfzs_t:
                if zst <= tick + 6 and tick <= zen and (sx - zx) * (sx - zx) + (sy - zy) * (sy - zy) <= (zr + 30.0) * (zr + 30.0):
                    near_obs = True
                    break
        if not near_obs and eff_avoid_storms:
            for scx, scy, sr, _ in storms_eff_t:
                if (sx - scx) * (sx - scx) + (sy - scy) * (sy - scy) <= (sr + 30.0) * (sr + 30.0):
                    near_obs = True
                    break
        if not near_obs and fcache is not None:
            base_ax, base_ay = cls.zermelo_preview_aim(sx, sy, wp_x, wp_y, eff_speed, fcache.winds_xy, wind, 0)
        else:
            base_ax, base_ay = PhysicsTwin.wind_compensated_aim(sx, sy, wp_x, wp_y, eff_speed, wind)
        bvx, bvy = base_ax - sx, base_ay - sy
        bvlen = _hypot(bvx, bvy)

        hub_r_sq = HUB_DOCK_RADIUS * HUB_DOCK_RADIUS
        goal_at_hub = False
        for hx, hy in hubs_t:
            if (gx - hx) * (gx - hx) + (gy - hy) * (gy - hy) <= hub_r_sq:
                goal_at_hub = True
                break
        candidates: list[tuple[float, float]] = [(base_ax, base_ay)]
        # Include direct wind-compensated aim when near a hub dock rim or during RTB detours so inflated NFZ waypoints never orbit
        if reason is not None and goal_at_hub and ((allow_goal_storm and not nfz_start) or _hypot(gx - sx, gy - sy) <= eff_speed + 20.0):
            d_ax, d_ay = PhysicsTwin.wind_compensated_aim(sx, sy, gx, gy, eff_speed, wind)
            candidates.append((d_ax, d_ay))
        if bvlen > 1e-4:
            for cs, sn in _STEER_ROTATIONS[1:]:
                ax0, ay0 = sx + bvx * cs - bvy * sn, sy + bvx * sn + bvy * cs
                candidates.append((0.0 if ax0 < 0.0 else (MAP_SIZE if ax0 > MAP_SIZE else ax0),
                                   0.0 if ay0 < 0.0 else (MAP_SIZE if ay0 > MAP_SIZE else ay0)))
            for frac in (0.65, 0.35):
                ax0, ay0 = sx + bvx * frac, sy + bvy * frac
                candidates.append((0.0 if ax0 < 0.0 else (MAP_SIZE if ax0 > MAP_SIZE else ax0),
                                   0.0 if ay0 < 0.0 else (MAP_SIZE if ay0 > MAP_SIZE else ay0)))
        else:
            for cs, sn in _STEER_ROTATIONS:
                ax0, ay0 = sx + cs * eff_speed, sy + sn * eff_speed
                candidates.append((0.0 if ax0 < 0.0 else (MAP_SIZE if ax0 > MAP_SIZE else ax0),
                                   0.0 if ay0 < 0.0 else (MAP_SIZE if ay0 > MAP_SIZE else ay0)))

        if storm_start and not goal_in_storm:
            for scx, scy, sr, _ in storms_t:
                ds = _hypot(sx - scx, sy - scy)
                if 1e-6 < ds <= sr + 1.0:
                    candidates.append((clamp_coord(sx + (sx - scx) / ds * eff_speed), clamp_coord(sy + (sy - scy) / ds * eff_speed)))
        if nfz_start:
            for zx, zy, zr, _ in active_nfzs_t:
                dz = _hypot(sx - zx, sy - zy)
                if 1e-6 < dz <= zr + 1.0:
                    candidates.append((clamp_coord(sx + (sx - zx) / dz * eff_speed), clamp_coord(sy + (sy - zy) / dz * eff_speed)))

        storm_pen = CFG["STORM_STEER_PENALTY"]
        best_tuple: tuple[float, float, float, float, float, bool, bool] | None = None
        best_cost = 1e18
        best_prog_tuple: tuple[float, float, float, float, float, bool, bool] | None = None
        best_prog_cost = 1e18
        for ax, ay in candidates:
            nx, ny, _adist, drain, s_hit, n_hit = _sim_move_t(sx, sy, ax, ay, max_spd, base_dr, pw, wx, wy, storms_t, active_nfzs_t)
            lands_at_hub = False
            for hx, hy in hubs_t:
                if (nx - hx) * (nx - hx) + (ny - hy) * (ny - hy) <= hub_r_sq:
                    lands_at_hub = True
                    break
            lands_in_next_nfz = False
            for zx, zy, zr, _ in next_nfzs_t:
                if (nx - zx) * (nx - zx) + (ny - zy) * (ny - zy) <= (zr + 1.0) * (zr + 1.0):
                    lands_in_next_nfz = True
                    break
            if goal_at_hub and lands_at_hub and (nx - gx) * (nx - gx) + (ny - gy) * (ny - gy) <= 16.0 and not n_hit and not lands_in_next_nfz:
                cost = -50.0 + 0.15 * _hypot(nx - gx, ny - gy) + 2.0 * drain
            else:
                cost = _hypot(nx - wp_x, ny - wp_y) + 0.15 * _hypot(nx - gx, ny - gy) + 2.0 * drain
            if n_hit:
                cost += 100000.0
            if lands_in_next_nfz and not lands_at_hub:
                cost += 50000.0
            if s_hit and eff_avoid_storms and not (allow_goal_storm and lands_at_hub):
                cost += (120.0 if _pt_in_t(nx, ny, storms_t) else 10.0) if storm_start else storm_pen
            if cost < best_cost:
                best_cost, best_tuple = cost, (ax, ay, nx, ny, drain, s_hit, n_hit)
            if allow_goal_storm and not n_hit and (not lands_in_next_nfz or lands_at_hub):
                pc = _hypot(nx - gx, ny - gy) + 2.0 * drain + (storm_pen * 0.25 if (s_hit and eff_avoid_storms) else 0.0)
                if pc < best_prog_cost:
                    best_prog_cost, best_prog_tuple = pc, (ax, ay, nx, ny, drain, s_hit, n_hit)

        assert best_tuple is not None
        if (allow_goal_storm and not nfz_start and best_prog_tuple is not None
                and _hypot(best_tuple[2] - gx, best_tuple[3] - gy) > _hypot(sx - gx, sy - gy) - 1.0
                and _hypot(best_prog_tuple[2] - gx, best_prog_tuple[3] - gy) < _hypot(sx - gx, sy - gy) - 3.0):
            best_tuple = best_prog_tuple
        ax, ay, nx, ny, drain, s_hit, n_hit = best_tuple
        if reason is None and _hypot(ax - base_ax, ay - base_ay) > 5.0:
            if any(zst <= tick + 2 and tick <= zen for _zx, _zy, _zr, zst, zen in all_nfzs_t):
                reason = "nfz_detour"
            elif storms_t:
                reason = "storm_avoid"
        return ax, ay, nx, ny, drain, s_hit, n_hit, reason

    @classmethod
    def exact_rollout_leg(
        cls, sx: float, sy: float, gx: float, gy: float, stop_radius: float, drone_class: str,
        payload_weight: float, start_tick: int, winds_seq: list[dict[str, float]],
        storms_seq: list[list[dict[str, Any]]], nfzs: list[dict[str, Any]],
        max_steps: int = 40, avoid_storms: bool = True,
        fcache: ForecastCache | None = None,
    ) -> LegResult:
        """Fast flat-tuple exact tick-by-tick rollout using ForecastCache."""
        _hypot = math.hypot
        stop_r_sq = stop_radius * stop_radius
        if (gx - sx) * (gx - sx) + (gy - sy) * (gy - sy) <= stop_r_sq:
            return LegResult(0, 0.0, sx, sy, 0, 0, True)

        spec = DRONE_SPECS[drone_class]
        max_spd, base_dr = spec["max_speed"], spec["base_drain"]
        cx, cy = sx, sy
        total_batt, storm_ticks, nfz_hits = 0.0, 0, 0
        edge_r = max(0.0, stop_radius - 1.5)

        if fcache is None:
            fcache = ForecastCache(start_tick, winds_seq, storms_seq, nfzs, [])
        base_t = fcache.base_tick
        winds_xy = fcache.winds_xy
        storms_t_seq = fcache.storms_t
        storms_eff_seq = fcache.storms_eff_t
        active_nfzs_seq = fcache.active_nfzs_t
        all_nfzs_t = fcache.all_nfzs_t
        h_max = len(winds_xy) - 1
        nfz_max = len(active_nfzs_seq) - 1

        for step_idx in range(1, max_steps + 1):
            t_cur = start_tick + step_idx - 1
            if t_cur >= fcache.max_ticks:
                return LegResult(step_idx - 1, total_batt, cx, cy, storm_ticks, nfz_hits, False)
            off = t_cur - base_t
            if off < 0:
                off = 0
            f_idx = off if off <= h_max else h_max
            n_idx = off if off <= nfz_max else nfz_max
            wx, wy = winds_xy[f_idx]
            s_cur_t = storms_t_seq[f_idx]
            se_cur_t = storms_eff_seq[f_idx]
            act_nfz_t = active_nfzs_seq[n_idx]

            # Edge target inline
            edx, edy = gx - cx, gy - cy
            ed = _hypot(edx, edy)
            if ed <= edge_r:
                ex, ey = cx, cy
            else:
                sc_e = (ed - edge_r) / ed
                ex = cx + edx * sc_e
                ey = cy + edy * sc_e
                ex = 0.0 if ex < 0.0 else (MAP_SIZE if ex > MAP_SIZE else ex)
                ey = 0.0 if ey < 0.0 else (MAP_SIZE if ey > MAP_SIZE else ey)

            eff_avoid = avoid_storms and not _pt_in_t(gx, gy, s_cur_t)
            if act_nfz_t or all_nfzs_t or (eff_avoid and se_cur_t):
                wp_x, wp_y, _ = cls.choose_waypoint_t(cx, cy, ex, ey, s_cur_t, se_cur_t, act_nfz_t, all_nfzs_t, t_cur, eff_avoid, max_spd, fcache.wp_cache if fcache is not None else None)
            else:
                wp_x, wp_y = ex, ey

            storm_start = _pt_in_t(cx, cy, s_cur_t)
            eff_speed = max_spd * (STORM_SPEED_MULT if storm_start else 1.0) * (NFZ_SPEED_MULT if _pt_in_t(cx, cy, act_nfz_t) else 1.0)

            # Inline wind-compensated aim
            vx, vy = wp_x - (cx + wx), wp_y - (cy + wy)
            vlen = _hypot(vx, vy)
            if vlen <= 1e-6:
                ax, ay = cx, cy
            elif vlen <= eff_speed:
                ax, ay = cx + vx, cy + vy
            else:
                ddx, ddy = wp_x - cx, wp_y - cy
                dd = _hypot(ddx, ddy)
                if dd > 1e-6:
                    ux, uy = ddx / dd, ddy / dd
                    w_par = wx * ux + wy * uy
                    w_px, w_py = wx - w_par * ux, wy - w_par * uy
                    w_perp_sq = w_px * w_px + w_py * w_py
                    if w_perp_sq < (0.85 * eff_speed) * (0.85 * eff_speed):
                        v_par = math.sqrt(eff_speed * eff_speed - w_perp_sq)
                        ax, ay = cx + ux * v_par - w_px, cy + uy * v_par - w_py
                    else:
                        sc_v = eff_speed / vlen
                        ax, ay = cx + vx * sc_v, cy + vy * sc_v
                else:
                    sc_v = eff_speed / vlen
                    ax, ay = cx + vx * sc_v, cy + vy * sc_v
            ax = 0.0 if ax < 0.0 else (MAP_SIZE if ax > MAP_SIZE else ax)
            ay = 0.0 if ay < 0.0 else (MAP_SIZE if ay > MAP_SIZE else ay)

            nx, ny, _ad, drain, s_hit, n_hit = _sim_move_t(cx, cy, ax, ay, max_spd, base_dr, payload_weight, wx, wy, s_cur_t, act_nfz_t)
            if n_hit or (s_hit and eff_avoid and not storm_start):
                bvx, bvy = ax - cx, ay - cy
                best_step = (nx, ny, drain, s_hit, n_hit, 1e18)
                for cs, sn in ((0.866, 0.5), (0.866, -0.5), (0.5, 0.866), (0.5, -0.866), (0.0, 1.0), (0.0, -1.0)):
                    rax = cx + bvx * cs - bvy * sn
                    ray = cy + bvx * sn + bvy * cs
                    rax = 0.0 if rax < 0.0 else (MAP_SIZE if rax > MAP_SIZE else rax)
                    ray = 0.0 if ray < 0.0 else (MAP_SIZE if ray > MAP_SIZE else ray)
                    tnx, tny, _tad, td, ts, tn = _sim_move_t(cx, cy, rax, ray, max_spd, base_dr, payload_weight, wx, wy, s_cur_t, act_nfz_t)
                    c_val = _hypot(tnx - ex, tny - ey) + (5000.0 if tn else 0.0) + (180.0 if (ts and eff_avoid) else 0.0)
                    if c_val < best_step[5]:
                        best_step = (tnx, tny, td, ts, tn, c_val)
                nx, ny, drain, s_hit, n_hit, _ = best_step

            cx, cy = nx, ny
            total_batt += drain
            storm_ticks += int(s_hit)
            nfz_hits += int(n_hit)
            if (gx - cx) * (gx - cx) + (gy - cy) * (gy - cy) <= stop_r_sq:
                return LegResult(step_idx, total_batt, cx, cy, storm_ticks, nfz_hits, True)
        return LegResult(max_steps, total_batt, cx, cy, storm_ticks, nfz_hits, False)


# ============================================================================
# 5. Energy, Blackout & Pad-Contention Manager
# ============================================================================

class EnergyManager:
    """Blackout-aware recovery hub selection and exact pad-queue prediction."""

    @staticmethod
    def hub_is_powered_at(hub_id: str, arrival_tick: int, blackouts: list[dict[str, Any]]) -> bool:
        return not any(b["hub_id"] == hub_id and b["start_tick"] <= arrival_tick <= b["end_tick"] for b in blackouts)

    @staticmethod
    def blackout_end_if_out(hub_id: str, tick: int, blackouts: list[dict[str, Any]]) -> int | None:
        for b in blackouts:
            if b["hub_id"] == hub_id and b["start_tick"] <= tick <= b["end_tick"]:
                return b["end_tick"]
        return None

    @classmethod
    def best_recovery_hub(
        cls, x: float, y: float, drone_class: str, payload_weight: float, tick: int,
        hubs: list[dict[str, Any]], blackouts: list[dict[str, Any]],
        winds_seq: list[dict[str, float]], storms_seq: list[list[dict[str, Any]]],
        nfzs: list[dict[str, Any]], require_power: bool = True, exact: bool = True,
        fcache: ForecastCache | None = None,
    ) -> tuple[dict[str, Any], LegResult]:
        """Find minimum-battery hub with per-tick cache and lower-bound pruning."""
        if fcache is not None and len(hubs) == len(fcache.hubs_t):
            ckey = (round(x, 1), round(y, 1), drone_class, round(payload_weight, 1), tick, require_power, exact)
            cached = fcache.rec_cache.get(ckey)
            if cached is not None:
                return cached
        else:
            ckey = None

        _hypot = math.hypot
        spec = DRONE_SPECS[drone_class]
        w0_mag = _hypot(winds_seq[0]["vx"], winds_seq[0]["vy"]) if winds_seq else 0.0
        max_spd = spec["max_speed"] + max(9.0, WIND_DRIFT_FACTOR * w0_mag + 1.0)
        base_pw = spec["base_drain"] + WEIGHT_DRAIN_COEFF * payload_weight
        rtb_mult = CFG["RTB_SAFETY_MULT"]
        st_extra_val = CFG["STORM_HUB_EXTRA"]
        h_max_st = len(storms_seq) - 1

        best_powered: tuple[float, dict[str, Any], LegResult] | None = None
        best_any: tuple[float, dict[str, Any], LegResult] | None = None

        ranked_hubs = sorted(hubs, key=lambda hub: (_hypot(x - hub["x"], y - hub["y"]), round(hub["x"], 2), round(hub["y"], 2)))
        for h in ranked_hubs:
            hx, hy = h["x"], h["y"]
            d_raw = _hypot(x - hx, y - hy)
            d_net = 0.0 if d_raw <= HUB_DOCK_RADIUS else (d_raw - HUB_DOCK_RADIUS)
            # Safe optimistic lower-bound battery to prune obviously worse distant hubs
            lb_ticks = 0 if d_net <= 1e-6 else int(math.ceil(d_net / max_spd))
            lb_cost = (lb_ticks * base_pw + DIST_DRAIN_COEFF * d_net) * rtb_mult
            if best_powered is not None and lb_cost >= best_powered[0]:
                if require_power or (best_any is not None and lb_cost >= best_any[0]):
                    continue

            # Aim at NFZ-free dock rim if any active/imminent NFZ overlaps this hub's dock ring
            tx_h, ty_h, stop_r_h = hx, hy, HUB_DOCK_RADIUS
            hub_swallowed = False
            for z in nfzs:
                if z["start_tick"] <= tick + 16 and tick <= z["end_tick"]:
                    dz_h = _hypot(hx - z["x"], hy - z["y"])
                    if dz_h + HUB_DOCK_RADIUS - 1.5 <= z["radius"]:
                        hub_swallowed = True
                        break
                    if dz_h <= z["radius"] + HUB_DOCK_RADIUS + 2.0:
                        stx, sty = PhysicsTwin.safe_hub_target(x, y, hx, hy, nfzs, tick)
                        if _hypot(stx - z["x"], sty - z["y"]) > z["radius"] + 1.5:
                            tx_h, ty_h, stop_r_h = stx, sty, 8.0
                        else:
                            hub_swallowed = True
                        break

            if exact:
                leg = Navigator.exact_rollout_leg(x, y, tx_h, ty_h, stop_r_h, drone_class, payload_weight, tick, winds_seq, storms_seq, nfzs, 38, True, fcache=fcache)
                if not leg.reached:
                    leg = Navigator.exact_rollout_leg(x, y, tx_h, ty_h, stop_r_h, drone_class, payload_weight, tick, winds_seq, storms_seq, nfzs, 42, False, fcache=fcache)
            else:
                leg = Navigator.fast_estimate_leg(x, y, tx_h, ty_h, stop_r_h, drone_class, payload_weight, winds_seq[0], storms_seq[0], nfzs, tick, fcache=fcache)

            arr_dt = leg.ticks if leg.ticks <= h_max_st else h_max_st
            storm_extra = 0.0
            if fcache is not None:
                for scx, scy, er, _ in fcache.storms_eff_t[arr_dt]:
                    lim = er + 45.0
                    if (hx - scx) * (hx - scx) + (hy - scy) * (hy - scy) <= lim * lim:
                        storm_extra = st_extra_val
                        break
            else:
                for s in storms_seq[arr_dt]:
                    if _hypot(hx - s["x"], hy - s["y"]) <= max(s["radius"], s.get("target_radius", s["radius"])) + 45.0:
                        storm_extra = st_extra_val
                        break

            eff_batt = leg.battery * rtb_mult + storm_extra
            arr_t = tick + leg.ticks
            hub_nfz_pen = 200.0 if hub_swallowed else 0.0
            raw_cost = eff_batt + (500.0 if not leg.reached else 0.0) + 50.0 * leg.nfz_hits
            adj_leg = LegResult(leg.ticks, eff_batt, leg.end_x, leg.end_y, leg.storm_ticks, leg.nfz_hits, leg.reached)

            if best_any is None or raw_cost < best_any[0]:
                best_any = (raw_cost, h, adj_leg)
            b_end = cls.blackout_end_if_out(h["id"], arr_t, blackouts)
            if (b_end is None or (b_end - arr_t) <= 4) and (best_powered is None or raw_cost + hub_nfz_pen < best_powered[0]):
                best_powered = (raw_cost + hub_nfz_pen, h, adj_leg)

        res = (best_powered[1], best_powered[2]) if (require_power and best_powered is not None) else (best_any[1], best_any[2])  # type: ignore[index]
        if ckey is not None and fcache is not None:
            fcache.rec_cache[ckey] = res
        return res

    @staticmethod
    def predict_pad_winners(hub_id: str, hubs_by_id: dict[str, dict[str, Any]],
                            blackouts: list[dict[str, Any]], tick: int,
                            requesting_drones: list[dict[str, Any]]) -> set[str]:
        """Exact deterministic pad winner prediction matching engine.py:1027."""
        if not EnergyManager.hub_is_powered_at(hub_id, tick, blackouts):
            return set()
        pads = hubs_by_id[hub_id]["charge_pads"]
        ranked = sorted(requesting_drones, key=lambda d: (d["battery"] / d["max_battery"], d["id"]))
        return {d["id"] for d in ranked[:pads]}


# ============================================================================
# 6. Action Sanitizer
# ============================================================================

def sanitize_actions(raw_actions: list[dict[str, Any]], state: dict[str, Any]) -> list[dict[str, Any]]:
    """Enforce exact engine/validator invariants so invalid_actions == 0."""
    drones_by_id = {d["id"]: d for d in state["drones"]}
    hubs_by_id = {h["id"]: h for h in state["hubs"]}
    orders_by_id = {o["id"]: o for o in state["orders"]}
    clean: list[dict[str, Any]] = []
    seen: set[str] = set()

    for act in raw_actions:
        if type(act) is not dict:
            continue
        did, atype = act.get("drone_id"), act.get("type")
        if type(did) is not str or did not in drones_by_id or did in seen:
            continue
        drone = drones_by_id[did]
        if drone["crashed"]:
            continue
        raw_lbl = act.get("debug_label")
        lbl = raw_lbl[:32] if type(raw_lbl) is str and raw_lbl else None

        def _emit(payload: dict[str, Any]) -> None:
            if lbl is not None:
                payload["debug_label"] = lbl
            clean.append(payload)
            seen.add(did)

        if atype == "MOVE":
            fx, fy = clamp_coord(float(act["x"])), clamp_coord(float(act["y"]))
            if distance(drone["x"], drone["y"], fx, fy) <= 1e-5 and any(
                distance(drone["x"], drone["y"], h["x"], h["y"]) <= HUB_DOCK_RADIUS for h in state["hubs"]
            ):
                _emit({"type": "IDLE", "drone_id": did})
            else:
                _emit({"type": "MOVE", "drone_id": did, "x": fx, "y": fy})
        elif atype == "LOAD":
            hid, oids = act.get("hub_id"), act.get("order_ids")
            if type(hid) is not str or hid not in hubs_by_id or type(oids) is not list:
                continue
            hub = hubs_by_id[hid]
            if distance(drone["x"], drone["y"], hub["x"], hub["y"]) > HUB_DOCK_RADIUS:
                continue
            ok_oids: list[str] = []
            w_cur, w_max = float(drone["payload_weight"]), float(drone["max_payload"])
            for oid in oids:
                if type(oid) is str and oid not in ok_oids:
                    o = orders_by_id.get(oid)
                    if o is not None and o["status"] == "AVAILABLE" and o["hub_id"] == hid and w_cur + o["weight"] <= w_max + 1e-6:
                        ok_oids.append(oid)
                        w_cur += o["weight"]
            if ok_oids:
                _emit({"type": "LOAD", "drone_id": did, "hub_id": hid, "order_ids": ok_oids})
        elif atype == "UNLOAD":
            hid, oids = act.get("hub_id"), act.get("order_ids")
            if type(hid) is not str or hid not in hubs_by_id or type(oids) is not list:
                continue
            if distance(drone["x"], drone["y"], hubs_by_id[hid]["x"], hubs_by_id[hid]["y"]) > HUB_DOCK_RADIUS:
                continue
            ok_oids = [oid for oid in oids if type(oid) is str and oid in drone["cargo"] and oid in orders_by_id]
            if ok_oids:
                _emit({"type": "UNLOAD", "drone_id": did, "hub_id": hid, "order_ids": ok_oids})
        elif atype == "DELIVER":
            oid = act.get("order_id")
            if type(oid) is str and oid in drone["cargo"] and oid in orders_by_id:
                o = orders_by_id[oid]
                if distance(drone["x"], drone["y"], o["x"], o["y"]) <= DELIVERY_RADIUS:
                    _emit({"type": "DELIVER", "drone_id": did, "order_id": oid})
        elif atype == "CHARGE":
            hid = act.get("hub_id")
            if type(hid) is str and hid in hubs_by_id and distance(drone["x"], drone["y"], hubs_by_id[hid]["x"], hubs_by_id[hid]["y"]) <= HUB_DOCK_RADIUS:
                _emit({"type": "CHARGE", "drone_id": did, "hub_id": hid})
        elif atype == "IDLE":
            _emit({"type": "IDLE", "drone_id": did})
    return clean


# ============================================================================
# 6b. Global Assignment Helper (Pure-Python Hungarian)
# ============================================================================


def hungarian_min_cost(cost: list[list[float]]) -> list[int]:
    """Exact O(n^2 m) Kuhn-Munkres min-cost assignment (m >= n; pads if needed)."""
    if not cost or not cost[0]:
        return []
    n = len(cost)
    m = len(cost[0])
    if m < n:
        pad = n - m
        cost = [row + [0.0] * pad for row in cost]
        m = n
    inf = 1e18
    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            row_i0 = cost[i0 - 1]
            delta = inf
            j1 = 0
            ui0 = u[i0]
            for j in range(1, m + 1):
                if not used[j]:
                    cur = row_i0[j - 1] - ui0 - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    ans = [-1] * n
    for j in range(1, m + 1):
        if p[j] > 0:
            ans[p[j] - 1] = j - 1
    return ans


# ============================================================================
# 7. SkyFleetController
# ============================================================================

class SkyFleetController:
    """M1 Safe Core autonomous drone controller."""

    def select_fleet(self, config: dict[str, Any]) -> list[dict[str, str]] | None:
        """Stateless Little's Law minimax-regret fleet draft ordered HEAVY -> RUNNER -> SCOUT."""
        budget = int(config["fleet_budget"])
        max_size = int(config["max_fleet_size"])
        hubs = config["hubs"]
        if not hubs or budget < int(DRONE_SPECS["SCOUT"]["cost"]):
            return None

        cost_h = int(DRONE_SPECS["HEAVY"]["cost"])
        cost_r = int(DRONE_SPECS["RUNNER"]["cost"])
        cost_s = int(DRONE_SPECS["SCOUT"]["cost"])

        pair_dists = [
            distance(hubs[i]["x"], hubs[i]["y"], hubs[j]["x"], hubs[j]["y"])
            for i in range(len(hubs)) for j in range(i + 1, len(hubs))
        ]
        avg_hub_dist = (sum(pair_dists) / len(pair_dists)) if pair_dists else 300.0
        total_pads = sum(int(h["charge_pads"]) for h in hubs)
        recon_zones = config.get("initial_recon_zones", [])
        n_recon = len(recon_zones)
        wind0 = config.get("initial_wind") or {}
        wind_mag = math.hypot(float(wind0.get("vx", 0.0)), float(wind0.get("vy", 0.0)))
        n_storms = len(config.get("initial_storms", []))

        # Little's Law charging-pad active fleet saturation (~2.2 drones/pad)
        pad_cap = max(3.0, 2.2 * float(total_pads))
        min_h = 2 if (budget >= 700 and max_size >= 3 and 2 * cost_h + cost_s <= budget) else (1 if budget >= cost_h + cost_s else 0)
        min_s = 1 if (n_recon > 0 and budget >= min_h * cost_h + cost_s) else 0

        # Enumerate all budget-feasible (nH, nR, nS) mixes (<= 100 candidates, < 0.1 ms)
        mixes: list[tuple[int, int, int, int]] = []
        max_h = min(max_size, budget // cost_h)
        for nh in range(min_h, max_h + 1):
            rem_h = budget - nh * cost_h
            max_r = min(max_size - nh, rem_h // cost_r)
            for nr in range(0, max_r + 1):
                rem_hr = rem_h - nr * cost_r
                max_s = min(max_size - nh - nr, rem_hr // cost_s)
                if max_s < min_s:
                    continue
                # Maximize scouts for fixed (nh, nr) unless strictly capped by max_size
                ns = max_s
                if nh + nr + ns < 1:
                    continue
                spent = nh * cost_h + nr * cost_r + ns * cost_s
                mixes.append((nh, nr, ns, spent))

        if not mixes:
            return None

        # Evaluate each mix across 4 demand/environment regimes using concave pad saturation
        def _regime_utils(nh: int, nr: int, ns: int) -> tuple[float, float, float, float]:
            n_tot = float(nh + nr + ns)
            n_eff = min(n_tot, pad_cap) + 0.25 * max(0.0, n_tot - pad_cap)
            sc = n_eff / max(1.0, n_tot)
            # 1. Heavy Cargo Surge (protect >7.5 kg & 4-7.5 kg capacity)
            u_heavy = sc * (30.0 * min(float(nh), 4.0) + 19.0 * min(float(nr) + 0.4 * float(nh), 5.0) + 10.5 * float(ns))
            # 2. Perishable / Tight-Deadline Speed Surge (fast SCOUT + RUNNER + recon agility)
            u_speed = sc * (14.5 * float(nh) + 23.0 * float(nr) + 20.5 * float(ns)) + (4.0 if ns >= 2 else 0.0)
            # 3. Long-Haul / Frontier Spread (battery range: HEAVY 155, RUNNER 115, SCOUT 85)
            u_range = sc * (27.5 * float(nh) + 22.5 * float(nr) + 10.5 * float(ns))
            # 4. Gale / Pad-Starved Endurance (multi-order payload per charge cycle)
            u_gale = sc * (25.5 * float(nh) + 23.0 * float(nr) + 12.0 * float(ns))
            return u_heavy, u_speed, u_range, u_gale

        util_list = [_regime_utils(nh, nr, ns) for nh, nr, ns, _sp in mixes]
        opts = [max(u[r] for u in util_list) for r in range(4)]

        # Geometry-derived smooth regime weights (all >= 0.16 so minimax never has a blind spot)
        spread_f = clamp01((avg_hub_dist - 260.0) / 340.0)
        pad_starve_f = clamp01((budget / max(1.0, 100.0 * float(total_pads)) - 1.0) / 1.2)
        wind_f = clamp01((wind_mag - 8.0) / 14.0) + 0.25 * min(2, n_storms)
        w0 = 0.26
        w1 = 0.24 + 0.06 * min(2, n_recon)
        w2 = 0.22 + 0.18 * spread_f
        w3 = 0.22 + 0.16 * pad_starve_f + 0.12 * min(1.0, wind_f)
        w_sum = w0 + w1 + w2 + w3
        weights = (w0 / w_sum, w1 / w_sum, w2 / w_sum, w3 / w_sum)

        best_key: tuple[float, int, int, int] | None = None
        best_choice: tuple[int, int, int] = (0, 0, 0)
        for (nh, nr, ns, spent), u in zip(mixes, util_list):
            regrets = [(opts[r] - u[r]) / max(1.0, opts[r]) for r in range(4)]
            max_reg = max(regrets)
            avg_reg = sum(weights[r] * regrets[r] for r in range(4))
            loss = 0.55 * max_reg + 0.45 * avg_reg - 0.015 * (spent / max(1.0, float(budget)))
            key = (loss, -spent, -nh, -nr)
            if best_key is None or key < best_key:
                best_key = key
                best_choice = (nh, nr, ns)

        n_heavy, n_runner, n_scout = best_choice
        # Geometric centrality hub ordering -> 100% invariant to hub ID renaming or input list shuffling
        canon_hubs = sorted(
            hubs,
            key=lambda h: (-int(h["charge_pads"]), round(distance(h["x"], h["y"], 500.0, 500.0), 2), round(h["x"], 2), round(h["y"], 2)),
        )
        max_pads = max(h["charge_pads"] for h in canon_hubs)
        hub_slots = [h["id"] for lv in range(max_pads) for h in canon_hubs if h["charge_pads"] > lv] or [h["id"] for h in canon_hubs]
        scout_hub_pref: str | None = None
        if recon_zones:
            rz0 = min(recon_zones, key=lambda r: (r["active_tick"], round(r["x"], 2), round(r["y"], 2)))
            scout_hub_pref = min(canon_hubs, key=lambda h: (distance(h["x"], h["y"], rz0["x"], rz0["y"]), round(h["x"], 2), round(h["y"], 2)))["id"]

        draft: list[dict[str, str]] = []
        slot_idx = 0
        scout_pref_used = False
        for dclass, count in (("HEAVY", n_heavy), ("RUNNER", n_runner), ("SCOUT", n_scout)):
            for k in range(count):
                if dclass == "SCOUT" and k == 0 and scout_hub_pref is not None:
                    hid = scout_hub_pref
                    scout_pref_used = True
                else:
                    hid = hub_slots[slot_idx % len(hub_slots)]
                    slot_idx += 1
                    if dclass == "SCOUT" and scout_pref_used and hid == scout_hub_pref and len(set(hub_slots)) > 1:
                        hid = hub_slots[slot_idx % len(hub_slots)]
                        slot_idx += 1
                        scout_pref_used = False
                draft.append({"drone_class": dclass, "home_hub": hid})
        return draft

    def __init__(self, config: dict[str, Any]) -> None:
        self.max_ticks: int = int(config.get("max_ticks", 240))
        self.hubs_static: dict[str, dict[str, Any]] = {h["id"]: h for h in config["hubs"]}
        self.total_hidden_orders: int = sum(int(rz.get("hidden_order_count", 0)) for rz in config.get("initial_recon_zones", []))
        self.first_warn_ticks: dict[str, int] = {}
        self.seen_orders: dict[str, float] = {}
        self.delivered_count_est: int = 0
        self.useful_work_est: float = 0.0
        self.battery_used_est: float = 0.0
        self.fleet_drain_ewma: float = 2.6 * max(1, len(config.get("drones", [])))
        self.prev_batteries: dict[str, float] = {}
        self.prev_loaded_orders: dict[str, dict[str, Any]] = {}
        self.pitstop_target: dict[str, str] = {}
        self.seek_target_hub: dict[str, str] = {}
        self.min_nfz_lead: int = 10
        self._obs_min_nfz_lead: int | None = None
        h_list = list(self.hubs_static.values())
        pd = [distance(h_list[i]["x"], h_list[i]["y"], h_list[j]["x"], h_list[j]["y"])
              for i in range(len(h_list)) for j in range(i + 1, len(h_list))]
        self.avg_hub_dist: float = (sum(pd) / len(pd)) if pd else 350.0

    def _eg_start(self) -> int:
        return self.max_ticks - (240 - CFG["ENDGAME_START_TICK"])

    def _eg_stop_topup(self) -> int:
        return self.max_ticks - (240 - CFG["ENDGAME_STOP_TOPUP_TICK"])

    def _update_trackers(self, state: dict[str, Any]) -> None:
        tick = state["tick"]
        for s in state["storms"]:
            if s["surge_status"] == "WARNING":
                self.first_warn_ticks.setdefault(s["id"], tick)
            elif s["surge_status"] == "CALM":
                self.first_warn_ticks.pop(s["id"], None)
        for z in state["no_fly_zones"]:
            lead = int(z["start_tick"]) - int(z["warn_tick"])
            if lead > 0:
                if self._obs_min_nfz_lead is None or lead < self._obs_min_nfz_lead:
                    self._obs_min_nfz_lead = lead
                self.min_nfz_lead = min(14, self._obs_min_nfz_lead)

        cur_order_ids = {o["id"] for o in state["orders"]}
        for o in state["orders"]:
            oid = o["id"]
            if oid not in self.seen_orders:
                self.seen_orders[oid] = o["base_reward"] * PRIORITY_WEIGHTS.get(o["priority"], 1.0)
            if o["status"] == "LOADED":
                self.prev_loaded_orders[oid] = o

        for oid, old_o in list(self.prev_loaded_orders.items()):
            if oid not in cur_order_ids:
                if tick <= old_o["expire_tick"]:
                    self.delivered_count_est += 1
                    oh = self.hubs_static[old_o["origin_hub_id"]]
                    self.useful_work_est += (old_o["weight"] + WORK_WEIGHT_FLOOR) * distance(oh["x"], oh["y"], old_o["x"], old_o["y"])
                self.prev_loaded_orders.pop(oid, None)

        tick_drain = 0.0
        for d in state["drones"]:
            prev_b = self.prev_batteries.get(d["id"])
            if prev_b is not None and d["battery"] < prev_b:
                diff = prev_b - d["battery"]
                self.battery_used_est += diff
                tick_drain += diff
            self.prev_batteries[d["id"]] = d["battery"]
        if tick > 0:
            self.fleet_drain_ewma = 0.85 * self.fleet_drain_ewma + 0.15 * tick_drain

    def _estimate_tpw_and_orders(self, tick: int) -> tuple[float, float]:
        """Smoothed TPW_est & est_orders so Val/SLA/Early and Eff share true point units from tick 0."""
        seen_tpw = sum(self.seen_orders.values())
        frac = max(0.18, min(1.0, (tick + 20.0) / 220.0))
        proj_tpw = seen_tpw / frac
        proj_ord = (len(self.seen_orders) + self.total_hidden_orders) / frac
        w_obs = clamp01(tick / 60.0)
        tpw_est = max(32000.0, (1.0 - w_obs) * 45000.0 + w_obs * proj_tpw)
        est_orders = max(145.0, (1.0 - w_obs) * 155.0 + w_obs * proj_ord)
        return tpw_est, est_orders

    def _compute_alpha_pad(self, state: dict[str, Any]) -> float:
        """Dynamic charging opportunity-cost weight from queueing pad scarcity (>= 1.0)."""
        tick, hubs, blackouts = state["tick"], state["hubs"], state["hub_blackouts"]
        alive_n = max(1, sum(1 for d in state["drones"] if not d["crashed"]))
        online_pads = sum(h["charge_pads"] for h in hubs if EnergyManager.hub_is_powered_at(h["id"], tick, blackouts))
        pad_excess = max(0.0, (alive_n / max(1.0, float(online_pads))) - 1.0)
        drain_ratio = self.fleet_drain_ewma / max(1.0, CHARGE_RATE_PER_TICK * max(1, online_pads))
        return min(2.2, 1.0 + 0.55 * pad_excess + 0.45 * max(0.0, drain_ratio - 0.55))

    def _endgame_hover_reserve(self, x: float, y: float, t_after: int, state: dict[str, Any]) -> float | None:
        """Return worst-case battery to safely hover stationary from t_after..max_ticks-1, or None if NFZ-unsafe."""
        if not CFG["ENABLE_ENDGAME"]:
            return None
        last_tick = self.max_ticks - 1
        rem_ticks = max(0, self.max_ticks - t_after)
        if rem_ticks > self.min_nfz_lead:
            return None
        for z in state["no_fly_zones"]:
            if z["status"] in ("ACTIVE", "WARNING") and z["end_tick"] > t_after and z["start_tick"] <= last_tick:
                if distance(x, y, z["x"], z["y"]) <= z["radius"] + 3.0:
                    return None
        if any(distance(x, y, h["x"], h["y"]) <= HUB_DOCK_RADIUS for h in state["hubs"]):
            return 0.5
        if rem_ticks == 0:
            # Post tick-239 DELIVER buffer (>= 0.5 even if DELIVER occurs inside a storm)
            return 1.0
        return rem_ticks * (HOVER_DRAIN * STORM_BATTERY_MULT) + 1.5

    def _marginal_points(self, orders_seq: list[dict[str, Any]], deliv_ticks: list[int], load_tick: int,
                         delta_batt: float, tpw_est: float, est_orders: float) -> float:
        """Compute marginal scenario points (Value + SLA + Early + Efficiency)."""
        val_sla_early, delta_work = 0.0, 0.0
        for o, dt in zip(orders_seq, deliv_ticks):
            if dt >= self.max_ticks or dt > o["expire_tick"]:
                return -1e9
            base_val = o["base_reward"] * PRIORITY_WEIGHTS.get(o["priority"], 1.0)
            if o["perishable"] and o["decay_rate"] > 0.0:
                fl = o["first_loaded_tick"] if o["first_loaded_tick"] is not None else load_tick
                fresh = max(PERISHABLE_MIN_FRESHNESS, min(1.0, 1.0 - o["decay_rate"] * max(0, dt - fl)))
            else:
                fresh = 1.0
            fval = base_val * fresh
            if dt <= o["deadline_tick"]:
                pts = 700.0 * fval / tpw_est
                if o["priority"] in ("CRITICAL", "URGENT"):
                    span = max(1, o["deadline_tick"] - o["spawn_tick"])
                    pts += EARLY_BONUS_MAX * (fval * clamp01((o["deadline_tick"] - dt) / span)) / tpw_est
            else:
                pts = 225.0 * fval / tpw_est
            val_sla_early += pts
            oh = self.hubs_static[o["origin_hub_id"]]
            delta_work += (o["weight"] + WORK_WEIGHT_FLOOR) * distance(oh["x"], oh["y"], o["x"], o["y"])

        w0, e0 = self.useful_work_est, max(10.0, self.battery_used_est)
        cov_denom = max(1.0, 0.30 * est_orders)
        cov0 = clamp01(self.delivered_count_est / cov_denom)
        cov1 = clamp01((self.delivered_count_est + len(orders_seq)) / cov_denom)
        r0, r1 = w0 / e0, (w0 + delta_work) / (e0 + max(0.5, delta_batt))
        return val_sla_early + 175.0 * ((r1 / (r1 + EFFICIENCY_HALF_SAT)) * cov1 - (r0 / (r0 + EFFICIENCY_HALF_SAT)) * cov0)

    def _evaluate_sortie(
        self, drone: dict[str, Any], hub: dict[str, Any], orders_seq: list[dict[str, Any]],
        state: dict[str, Any], winds_seq: list[dict[str, float]], storms_seq: list[list[dict[str, Any]]],
        tpw_est: float, est_orders: float, exact: bool = False, fcache: ForecastCache | None = None,
        alpha_pad: float = 1.0,
    ) -> SortiePlan | None:
        """Estimate and score a candidate 1..4-order sortie from hub."""
        tick, dclass, max_batt = state["tick"], drone["drone_class"], drone["max_battery"]
        nfzs, blackouts, hubs = state["no_fly_zones"], state["hub_blackouts"], state["hubs"]

        def _leg(sx: float, sy: float, gx: float, gy: float, rad: float, pw: float, t0: int) -> LegResult:
            if exact:
                return Navigator.exact_rollout_leg(sx, sy, gx, gy, rad, dclass, pw, t0, winds_seq, storms_seq, nfzs, 42, True, fcache=fcache)
            return Navigator.fast_estimate_leg(sx, sy, gx, gy, rad, dclass, pw, winds_seq[0], storms_seq[0], nfzs, t0, fcache=fcache)

        at_src = distance(drone["x"], drone["y"], hub["x"], hub["y"]) <= HUB_DOCK_RADIUS
        if at_src:
            app_t, app_b, sx, sy = 0, 0.0, drone["x"], drone["y"]
        else:
            la = _leg(drone["x"], drone["y"], hub["x"], hub["y"], HUB_DOCK_RADIUS, 0.0, tick)
            if not la.reached or (exact and la.nfz_hits > 0):
                return None
            app_t, app_b, sx, sy = la.ticks, la.battery, la.end_x, la.end_y

        load_tick = tick + app_t
        if load_tick >= self.max_ticks - 2:
            return None

        # Option A: Direct delivery sequence
        cx, cy, cur_t = sx, sy, load_tick + 1
        cur_w = sum(o["weight"] for o in orders_seq)
        flight_batt, deliv_ticks, valid_direct = 0.0, [], True
        for o in orders_seq:
            leg = _leg(cx, cy, o["x"], o["y"], DELIVERY_RADIUS, cur_w, cur_t)
            if not leg.reached or leg.nfz_hits > 0:
                valid_direct = False
                break
            cur_t += leg.ticks
            flight_batt += leg.battery + 0.35
            if flight_batt > max_batt or cur_t >= self.max_ticks or cur_t > o["expire_tick"]:
                valid_direct = False
                break
            deliv_ticks.append(cur_t)
            cur_t += 1
            cx, cy, cur_w = leg.end_x, leg.end_y, max(0.0, cur_w - o["weight"])

        if valid_direct:
            use_any_hub = CFG["ENABLE_ENDGAME"] and cur_t >= self.max_ticks - 22
            rec_h, rec_leg = EnergyManager.best_recovery_hub(
                cx, cy, dclass, 0.0, cur_t, hubs, blackouts, winds_seq, storms_seq, nfzs, not use_any_hub, exact, fcache=fcache
            )
            rtb_ok = rec_leg.reached and rec_leg.nfz_hits == 0
            gale_extra = 0.65 * max(0.0, math.hypot(state["wind"]["vx"], state["wind"]["vy"]) - 21.5)
            rtb_req = (flight_batt + rec_leg.battery + CFG["PLAN_BATT_MARGIN"] + gale_extra) if rtb_ok else 1e9
            hover_res = self._endgame_hover_reserve(cx, cy, cur_t, state) if cur_t >= self._eg_start() else None
            hover_req = (flight_batt + hover_res + 3.0) if hover_res is not None else 1e9
            use_hover = hover_res is not None and hover_req < rtb_req

            if use_hover or rtb_ok:
                req_batt = hover_req if use_hover else rtb_req
                if req_batt <= max_batt:
                    chg_t = 0
                    if at_src and drone["battery"] < req_batt:
                        if not EnergyManager.hub_is_powered_at(hub["id"], tick, blackouts):
                            return None
                        chg_t = int(math.ceil((req_batt - drone["battery"]) / CHARGE_RATE_PER_TICK))
                    deliv_adj = [dt + chg_t for dt in deliv_ticks]
                    if use_hover and chg_t > 0:
                        hover_res_adj = self._endgame_hover_reserve(cx, cy, cur_t + chg_t, state)
                        if hover_res_adj is None:
                            use_hover = False
                            if not rtb_ok or rtb_req > max_batt:
                                return None
                            req_batt = rtb_req
                            chg_t = int(math.ceil(max(0.0, req_batt - drone["battery"]) / CHARGE_RATE_PER_TICK)) if at_src else 0
                            deliv_adj = [dt + chg_t for dt in deliv_ticks]
                    exp_buf = 0 if (CFG["ENABLE_ENDGAME"] and tick >= 210) else (2 if (exact and len(orders_seq) >= 2) else 0)
                    if all(dt < self.max_ticks and dt <= o["expire_tick"] - exp_buf for o, dt in zip(orders_seq, deliv_adj)):
                        if use_hover:
                            rem_h = max(0, self.max_ticks - (cur_t + chg_t))
                            tail_b = rem_h * HOVER_DRAIN
                            tail_t = 0
                            rec_id = hub["id"]
                        else:
                            tail_b = rec_leg.battery
                            tail_t = rec_leg.ticks
                            rec_id = rec_h["id"]
                        tot_b = app_b + flight_batt + tail_b
                        tot_t = app_t + chg_t + (cur_t - load_tick) + tail_t
                        pts = self._marginal_points(orders_seq, deliv_adj, load_tick + chg_t, tot_b, tpw_est, est_orders)
                        if pts > 0.0:
                            eff_t = max(1.0, float(tot_t) + alpha_pad * (tot_b / CHARGE_RATE_PER_TICK))
                            dl_buf = 1 if (not exact and len(orders_seq) >= 2) else 0
                            ot_cnt = sum(1 for o, dt in zip(orders_seq, deliv_adj) if dt <= o["deadline_tick"] - dl_buf)
                            lbl = f"batch_{len(orders_seq)}" if len(orders_seq) > 1 else ("end_drop" if use_hover else f"load_{orders_seq[0]['priority'][:4]}")
                            return SortiePlan(
                                hub["id"], [o["id"] for o in orders_seq], None, rec_id,
                                req_batt, tot_t, tot_b, pts / eff_t, lbl, ot_cnt, pts, eff_t,
                            )

        # Option B: Pit-stop charging at intermediate powered hub (1-order long-range)
        if CFG["ENABLE_PITSTOP"] and len(orders_seq) == 1:
            o = orders_seq[0]
            best_ps: SortiePlan | None = None
            d_orig = distance(hub["x"], hub["y"], o["x"], o["y"])
            for mid_h in hubs:
                if mid_h["id"] == hub["id"] or distance(mid_h["x"], mid_h["y"], o["x"], o["y"]) >= d_orig - 30.0:
                    continue
                l1 = _leg(sx, sy, mid_h["x"], mid_h["y"], HUB_DOCK_RADIUS, o["weight"], load_tick + 1)
                if not l1.reached or l1.nfz_hits > 0:
                    continue
                req_l1 = l1.battery * CFG["RTB_SAFETY_MULT"] + CFG["PLAN_BATT_MARGIN"]
                t_mid = load_tick + 1 + l1.ticks
                if req_l1 > max_batt or not EnergyManager.hub_is_powered_at(mid_h["id"], t_mid, blackouts):
                    continue
                l2 = _leg(mid_h["x"], mid_h["y"], o["x"], o["y"], DELIVERY_RADIUS, o["weight"], t_mid + 2)
                if not l2.reached or l2.nfz_hits > 0:
                    continue
                rec_h, rec_leg = EnergyManager.best_recovery_hub(
                    l2.end_x, l2.end_y, dclass, 0.0, t_mid + l2.ticks + 1, hubs, blackouts, winds_seq, storms_seq, nfzs, True, exact, fcache=fcache
                )
                req_l2 = l2.battery + 0.35 + rec_leg.battery + CFG["PLAN_BATT_MARGIN"]
                if not rec_leg.reached or rec_leg.nfz_hits > 0 or req_l2 > max_batt:
                    continue
                src_chg = 0
                batt_dep = drone["battery"] if at_src else max_batt
                if at_src and drone["battery"] < req_l1:
                    if not EnergyManager.hub_is_powered_at(hub["id"], tick, blackouts):
                        continue
                    src_chg = int(math.ceil((req_l1 - drone["battery"]) / CHARGE_RATE_PER_TICK))
                    batt_dep = min(max_batt, drone["battery"] + src_chg * CHARGE_RATE_PER_TICK)
                mid_chg = max(0, int(math.ceil((req_l2 - max(0.0, batt_dep - l1.battery)) / CHARGE_RATE_PER_TICK)))
                t_deliv = load_tick + src_chg + 1 + l1.ticks + mid_chg + l2.ticks
                if t_deliv >= self.max_ticks or t_deliv > o["expire_tick"]:
                    continue
                tot_b = app_b + l1.battery + l2.battery + 0.35 + rec_leg.battery
                tot_t = app_t + src_chg + 1 + l1.ticks + mid_chg + l2.ticks + 1 + rec_leg.ticks
                pts = self._marginal_points([o], [t_deliv], load_tick + src_chg, tot_b, tpw_est, est_orders)
                if pts > 0.0:
                    eff_t = max(1.0, float(tot_t) + alpha_pad * (tot_b / CHARGE_RATE_PER_TICK))
                    ot_cnt = 1 if t_deliv <= o["deadline_tick"] else 0
                    cand = SortiePlan(hub["id"], [o["id"]], mid_h["id"], rec_h["id"], req_l1, tot_t, tot_b,
                                      pts / eff_t, "pitstop", ot_cnt, pts, eff_t)
                    if best_ps is None or cand.score_rate > best_ps.score_rate:
                        best_ps = cand
            return best_ps
        return None

    def _expand_directional_batch(
        self, drone: dict[str, Any], hub: dict[str, Any], seed_plan: SortiePlan,
        avail_at_hub: list[dict[str, Any]], claimed_orders: set[str],
        orders_by_id: dict[str, dict[str, Any]], state: dict[str, Any],
        winds_seq: list[dict[str, float]], storms_seq: list[list[dict[str, Any]]],
        tpw_est: float, est_orders: float, fcache: ForecastCache, alpha_pad: float,
        lambda_tick: float, eval_budget: list[int] | None = None,
    ) -> SortiePlan:
        """Expand a direct local seed up to 4 stops (2 for SCOUT / fast perishables) via pruned <=4! TSP."""
        dclass = drone["drone_class"]
        max_k = 2 if dclass == "SCOUT" else CFG["MAX_BATCH_SIZE"]
        cur_plan = seed_plan
        cur_orders = [orders_by_id[oid] for oid in cur_plan.order_ids]
        hx, hy = hub["x"], hub["y"]
        powered_here = EnergyManager.hub_is_powered_at(hub["id"], state["tick"], state["hub_blackouts"])
        seed_ready = seed_plan.req_battery <= drone["battery"]

        while len(cur_orders) < max_k:
            if eval_budget is not None and eval_budget[0] <= 0:
                break
            if len(cur_orders) >= 2 and any(o["perishable"] and o["decay_rate"] >= 0.025 for o in cur_orders):
                break
            cur_w = sum(o["weight"] for o in cur_orders)
            rem_w = drone["max_payload"] - cur_w
            if rem_w < 1.0:
                break

            cur_ids = {o["id"] for o in cur_orders}
            last_o = cur_orders[-1]
            mates: list[tuple[float, float, float, dict[str, Any]]] = []
            for cand in avail_at_hub:
                cid = cand["id"]
                if cid in cur_ids or cid in claimed_orders or cand["weight"] > rem_w + 1e-6:
                    continue
                if len(cur_orders) >= 2 and cand["perishable"] and cand["decay_rate"] >= 0.025:
                    continue
                cx, cy = cand["x"], cand["y"]
                o0 = cur_orders[0]
                d_pre = distance(hx, hy, cx, cy) + distance(cx, cy, o0["x"], o0["y"]) - distance(hx, hy, o0["x"], o0["y"])
                d_post = min(distance(cx, cy, co["x"], co["y"]) for co in cur_orders)
                detour = min(d_pre, d_post, distance(last_o["x"], last_o["y"], cx, cy))
                if detour > 360.0:
                    continue
                pri_w = PRIORITY_WEIGHTS.get(cand["priority"], 1.0)
                mates.append((detour - 25.0 * pri_w, round(cx, 2), round(cy, 2), cand))

            if not mates:
                break
            mates.sort(key=lambda t4: (t4[0], t4[1], t4[2]))

            cur_surplus = cur_plan.total_pts - lambda_tick * cur_plan.eff_time
            best_next: SortiePlan | None = None
            best_surplus = cur_surplus
            max_allowed_batt = (
                drone["battery"]
                if not powered_here
                else (min(drone["max_battery"], drone["battery"] + 3.0 * CHARGE_RATE_PER_TICK) if seed_ready else drone["max_battery"])
            )
            mate_lim = 6 if len(cur_orders) == 1 else (5 if len(cur_orders) == 2 else 4)

            for _k, _mx, _my, mate in mates[:mate_lim]:
                if eval_budget is not None and eval_budget[0] <= 0:
                    break
                trial_set = cur_orders + [mate]
                perms = list(itertools.permutations(trial_set))
                if len(trial_set) >= 3:
                    # Prune 3!/4! permutations to top 4 by Euclidean path length + deadline order (12x faster on d09!)
                    def _perm_lb(p_seq: tuple[dict[str, Any], ...]) -> float:
                        px, py, acc = hx, hy, 0.0
                        for idx_p, po in enumerate(p_seq):
                            acc += distance(px, py, po["x"], po["y"]) + 1.5 * idx_p * max(0, 60 - (po["deadline_tick"] - state["tick"]))
                            px, py = po["x"], po["y"]
                        return acc
                    perms.sort(key=_perm_lb)
                    perms = perms[:4]
                for perm in perms:
                    if eval_budget is not None:
                        if eval_budget[0] <= 0:
                            break
                        eval_budget[0] -= 1
                    pb = self._evaluate_sortie(
                        drone, hub, list(perm), state, winds_seq, storms_seq,
                        tpw_est, est_orders, False, fcache=fcache, alpha_pad=alpha_pad,
                    )
                    if pb is None or pb.pitstop_hub_id is not None or pb.req_battery > max_allowed_batt:
                        continue
                    if pb.ontime_count < cur_plan.ontime_count:
                        continue
                    surplus = pb.total_pts - lambda_tick * pb.eff_time
                    extra_margin = 0.25 if (seed_ready and pb.req_battery > drone["battery"]) else 0.05
                    if surplus > best_surplus + extra_margin:
                        best_surplus = surplus
                        best_next = pb

            if best_next is None:
                break
            cur_plan = best_next
            cur_orders = [orders_by_id[oid] for oid in cur_plan.order_ids]

        return cur_plan

    def _safe_move_or_rtb(
        self, drone: dict[str, Any], gx: float, gy: float, state: dict[str, Any],
        winds_seq: list[dict[str, float]], storms_seq: list[list[dict[str, Any]]],
        label: str, is_rtb: bool = False, fcache: ForecastCache | None = None,
        verified_drop_safe: bool = False,
    ) -> dict[str, Any]:
        """Execute Navigator steering with Hard Safety Gate crash protection."""
        tick, wind, storms, nfzs = state["tick"], state["wind"], state["storms"], state["no_fly_zones"]
        blackouts, hubs = state["hub_blackouts"], state["hubs"]
        did, dclass, pw = drone["id"], drone["drone_class"], drone["payload_weight"]
        active_nfzs = [z for z in nfzs if z["status"] == "ACTIVE"]

        low_batt_rtb = is_rtb and (drone["battery"] <= 20.0 or (in_storm(drone["x"], drone["y"], storms) and drone["battery"] <= 32.0))
        ax, ay, nx, ny, drain, _s_hit, n_hit, detour_lbl = Navigator.steer_one_tick(
            drone, gx, gy, wind, storms, nfzs, hubs, tick, avoid_storms=not low_batt_rtb, allow_goal_storm=is_rtb, fcache=fcache
        )
        # Prevent RTB storm-avoidance detours from pushing a drone away from its hub against headwind/storms
        if is_rtb and not low_batt_rtb and not n_hit:
            d_now_g = distance(drone["x"], drone["y"], gx, gy)
            d_nxt_g = distance(nx, ny, gx, gy)
            if d_nxt_g >= d_now_g - 2.0 and drone["battery"] <= 0.72 * drone["max_battery"]:
                ax_d, ay_d, nx_d, ny_d, drain_d, _sh_d, nh_d, dl_d = Navigator.steer_one_tick(
                    drone, gx, gy, wind, storms, nfzs, hubs, tick, avoid_storms=False, allow_goal_storm=True, fcache=fcache
                )
                if not nh_d and distance(nx_d, ny_d, gx, gy) < d_nxt_g - 4.0 and drone["battery"] - drain_d >= CFG["STEP_CRASH_BUFFER"]:
                    ax, ay, nx, ny, drain, n_hit, detour_lbl = ax_d, ay_d, nx_d, ny_d, drain_d, nh_d, dl_d
        if n_hit and any(distance(drone["x"], drone["y"], h["x"], h["y"]) <= HUB_DOCK_RADIUS for h in hubs):
            return {"type": "IDLE", "drone_id": did, "debug_label": "nfz_wait"}
        eff_label = detour_lbl if detour_lbl is not None else label
        lands_at_hub = any(distance(nx, ny, h["x"], h["y"]) <= HUB_DOCK_RADIUS for h in hubs)
        batt_after = drone["battery"] - drain

        # Hard crash guard: never execute a step that risks crashing
        if batt_after < (0.02 if lands_at_hub else CFG["STEP_CRASH_BUFFER"]):
            if not is_rtb:
                rtb_h, _ = EnergyManager.best_recovery_hub(
                    drone["x"], drone["y"], dclass, pw, tick, hubs, blackouts, winds_seq, storms_seq, nfzs, False, True, fcache=fcache
                )
                ex, ey = PhysicsTwin.edge_target(drone["x"], drone["y"], rtb_h["x"], rtb_h["y"], CFG["HUB_EDGE_DIST"])
                return self._safe_move_or_rtb(drone, ex, ey, state, winds_seq, storms_seq, "rtb_safe", is_rtb=True, fcache=fcache)
            # Emergency short-step dock check onto closest hub outer edge (24.8 radius)
            nh = min(hubs, key=lambda h: distance(drone["x"], drone["y"], h["x"], h["y"]))
            ex_e, ey_e = PhysicsTwin.edge_target(drone["x"], drone["y"], nh["x"], nh["y"], HUB_DOCK_RADIUS - 0.25)
            eff_sp = DRONE_SPECS[dclass]["max_speed"] * (STORM_SPEED_MULT if in_storm(drone["x"], drone["y"], storms) else 1.0) * (NFZ_SPEED_MULT if in_nfz(drone["x"], drone["y"], active_nfzs) else 1.0)
            eax, eay = PhysicsTwin.wind_compensated_aim(drone["x"], drone["y"], ex_e, ey_e, eff_sp, wind)
            enx, eny, _, edrain, _, _ = PhysicsTwin.sim_move_step(drone["x"], drone["y"], eax, eay, dclass, pw, wind, storms, active_nfzs)
            if distance(enx, eny, nh["x"], nh["y"]) <= HUB_DOCK_RADIUS and drone["battery"] - edrain >= 0.005:
                return {"type": "MOVE", "drone_id": did, "x": eax, "y": eay, "debug_label": "rtb_safe"}
            ax2, ay2, nx2, ny2, drain2, _, _, _ = Navigator.steer_one_tick(drone, gx, gy, wind, storms, nfzs, hubs, tick, False, True, fcache=fcache)
            lands2 = any(distance(nx2, ny2, h["x"], h["y"]) <= HUB_DOCK_RADIUS for h in hubs)
            if drone["battery"] - drain2 >= (0.005 if lands2 else 0.05):
                return {"type": "MOVE", "drone_id": did, "x": ax2, "y": ay2, "debug_label": "rtb_safe"}
            return {"type": "IDLE", "drone_id": did, "debug_label": "rtb_safe"}

        if is_rtb or verified_drop_safe:
            return {"type": "MOVE", "drone_id": did, "x": ax, "y": ay, "debug_label": eff_label}

        # In-flight Safety Gate: ensure (nx, ny) retains safe return to a powered hub (or NFZ-safe endgame hover)
        use_any_hub = CFG["ENABLE_ENDGAME"] and tick + 1 >= self.max_ticks - 22
        _rec_h, rec_leg = EnergyManager.best_recovery_hub(
            nx, ny, dclass, pw, tick + 1, hubs, blackouts, winds_seq, storms_seq, nfzs, not use_any_hub, True, fcache=fcache
        )
        end_hover_ok = False
        if CFG["ENABLE_ENDGAME"] and tick >= self._eg_start():
            h_res = self._endgame_hover_reserve(nx, ny, tick + 1, state)
            if h_res is not None and batt_after >= h_res + 0.5:
                end_hover_ok = True
        if not end_hover_ok and (not rec_leg.reached or batt_after < rec_leg.battery + CFG["RTB_BATT_MARGIN"]):
            rtb_h, rtb_leg = EnergyManager.best_recovery_hub(
                drone["x"], drone["y"], dclass, pw, tick, hubs, blackouts, winds_seq, storms_seq, nfzs, not use_any_hub, True, fcache=fcache
            )
            if not rtb_leg.reached or drone["battery"] < rtb_leg.battery + 1.5:
                rtb_h, _ = EnergyManager.best_recovery_hub(
                    drone["x"], drone["y"], dclass, pw, tick, hubs, blackouts, winds_seq, storms_seq, nfzs, False, True, fcache=fcache
                )
            ex, ey = PhysicsTwin.edge_target(drone["x"], drone["y"], rtb_h["x"], rtb_h["y"], CFG["HUB_EDGE_DIST"])
            return self._safe_move_or_rtb(drone, ex, ey, state, winds_seq, storms_seq, "rtb_safe", is_rtb=True, fcache=fcache)
        return {"type": "MOVE", "drone_id": did, "x": ax, "y": ay, "debug_label": eff_label}

    def _decide_loaded_drone(
        self, drone: dict[str, Any], orders_by_id: dict[str, dict[str, Any]], state: dict[str, Any],
        winds_seq: list[dict[str, float]], storms_seq: list[list[dict[str, Any]]],
        fcache: ForecastCache,
    ) -> dict[str, Any]:
        """Handle a committed LOADED drone (deliver, pit-stop charge, or safety RTB)."""
        did, tick, hubs = drone["id"], state["tick"], state["hubs"]
        hubs_by_id = {h["id"]: h for h in hubs}
        storms, nfzs, blackouts = state["storms"], state["no_fly_zones"], state["hub_blackouts"]
        active_nfzs = [z for z in nfzs if z["status"] == "ACTIVE"]

        cargo_orders = [orders_by_id[oid] for oid in drone["cargo"] if oid in orders_by_id]
        if not cargo_orders:
            return {"type": "IDLE", "drone_id": did, "debug_label": "idle"}

        if 2 <= len(cargo_orders) <= 4:
            best_seq = cargo_orders
            best_val = -1e18
            for perm in itertools.permutations(cargo_orders):
                px, py, pt, pw_cur = drone["x"], drone["y"], tick, drone["payload_weight"]
                val_acc = 0.0
                for co in perm:
                    lg = Navigator.fast_estimate_leg(px, py, co["x"], co["y"], DELIVERY_RADIUS, drone["drone_class"], pw_cur, winds_seq[0], storms_seq[0], nfzs, pt)
                    pt += lg.ticks
                    base_v = co["base_reward"] * PRIORITY_WEIGHTS.get(co["priority"], 1.0)
                    if pt > co["expire_tick"] or pt >= self.max_ticks:
                        val_acc -= 1000.0 + base_v
                    else:
                        fr = max(PERISHABLE_MIN_FRESHNESS, 1.0 - co["decay_rate"] * max(0, pt - (co["first_loaded_tick"] or tick))) if co["perishable"] else 1.0
                        val_acc += base_v * fr * (3.0 if pt <= co["deadline_tick"] else 1.0) - 2.0 * lg.ticks
                    pt += 1
                    px, py, pw_cur = lg.end_x, lg.end_y, max(0.0, pw_cur - co["weight"])
                if val_acc > best_val:
                    best_val = val_acc
                    best_seq = list(perm)
            cargo_orders = best_seq
        else:
            cargo_orders.sort(key=lambda o: (o["deadline_tick"], distance(drone["x"], drone["y"], o["x"], o["y"]), o["id"]))
        target_o = cargo_orders[0]

        # 1. Deliver immediately if in radius and post-drop recovery (or NFZ-safe endgame hover) is safe
        for co in cargo_orders:
            if distance(drone["x"], drone["y"], co["x"], co["y"]) <= DELIVERY_RADIUS:
                d_drain, d_nfz = PhysicsTwin.sim_deliver_drain(drone["x"], drone["y"], hubs, storms, active_nfzs)
                if not d_nfz and drone["battery"] - d_drain >= CFG["STEP_CRASH_BUFFER"]:
                    rem_w = max(0.0, drone["payload_weight"] - co["weight"])
                    _rh, r_leg = EnergyManager.best_recovery_hub(
                        drone["x"], drone["y"], drone["drone_class"], rem_w, tick + 1, hubs, blackouts, winds_seq, storms_seq, nfzs, False, True, fcache=fcache
                    )
                    rtb_deliv_ok = r_leg.reached and drone["battery"] - d_drain >= r_leg.battery + 2.5
                    hover_deliv_ok = False
                    if CFG["ENABLE_ENDGAME"] and tick >= self._eg_start():
                        h_res = self._endgame_hover_reserve(drone["x"], drone["y"], tick + 1, state)
                        if h_res is not None:
                            min_after = 0.5 if tick == self.max_ticks - 1 else h_res
                            hover_deliv_ok = (drone["battery"] - d_drain) >= min_after
                    if rtb_deliv_ok or hover_deliv_ok:
                        self.pitstop_target.pop(did, None)
                        return {"type": "DELIVER", "drone_id": did, "order_id": co["id"], "debug_label": f"deliv_{co['priority'][:1]}"}

        # 2. Check if direct delivery + recovery (or NFZ-safe endgame hover) is safe on current battery
        leg_drop = Navigator.exact_rollout_leg(
            drone["x"], drone["y"], target_o["x"], target_o["y"], DELIVERY_RADIUS,
            drone["drone_class"], drone["payload_weight"], tick, winds_seq, storms_seq, nfzs, 42, True, fcache=fcache
        )
        rem_w = max(0.0, drone["payload_weight"] - target_o["weight"])
        t_after_drop = tick + leg_drop.ticks + 1
        use_any_rec = CFG["ENABLE_ENDGAME"] and t_after_drop >= self.max_ticks - 22
        _rh, rec_leg = EnergyManager.best_recovery_hub(
            leg_drop.end_x, leg_drop.end_y, drone["drone_class"], rem_w, t_after_drop,
            hubs, blackouts, winds_seq, storms_seq, nfzs, not use_any_rec, True, fcache=fcache
        )
        rtb_tail = (rec_leg.battery + CFG["RTB_BATT_MARGIN"]) if rec_leg.reached else 1e9
        h_tail_res = self._endgame_hover_reserve(leg_drop.end_x, leg_drop.end_y, t_after_drop, state) if t_after_drop >= self._eg_start() else None
        tail_need = min(rtb_tail, h_tail_res + 0.8) if h_tail_res is not None else rtb_tail
        direct_need = leg_drop.battery + 0.5 + tail_need

        if leg_drop.reached and tail_need < 1e8 and drone["battery"] >= direct_need:
            self.pitstop_target.pop(did, None)
            ex, ey = PhysicsTwin.edge_target(drone["x"], drone["y"], target_o["x"], target_o["y"], CFG["DELIV_EDGE_DIST"])
            lbl = f"batch_{len(cargo_orders)}" if len(cargo_orders) > 1 else f"drop_{target_o['priority'][:4]}"
            return self._safe_move_or_rtb(
                drone, ex, ey, state, winds_seq, storms_seq, lbl,
                is_rtb=False, fcache=fcache, verified_drop_safe=True,
            )

        # 3. Pit-stop charge (or NFZ-safe endgame hover if no time/battery to pitstop & deliver)
        here_hub = next((h for h in hubs if distance(drone["x"], drone["y"], h["x"], h["y"]) <= HUB_DOCK_RADIUS), None)
        if here_hub is None and CFG["ENABLE_ENDGAME"] and tick >= self._eg_start():
            h_now = self._endgame_hover_reserve(drone["x"], drone["y"], tick, state)
            if h_now is not None and drone["battery"] >= h_now:
                _any_h, any_leg = EnergyManager.best_recovery_hub(
                    drone["x"], drone["y"], drone["drone_class"], drone["payload_weight"], tick,
                    hubs, blackouts, winds_seq, storms_seq, nfzs, False, True, fcache=fcache
                )
                # If hub cannot be reached safely with margin, or too late to charge & deliver, hover safely to buzzer
                if (not any_leg.reached
                        or drone["battery"] < any_leg.battery + CFG["RTB_BATT_MARGIN"]
                        or tick + any_leg.ticks + 4 >= self.max_ticks):
                    return {"type": "IDLE", "drone_id": did, "debug_label": "end_hover"}
        if here_hub is not None and EnergyManager.hub_is_powered_at(here_hub["id"], tick, blackouts):
            if direct_need <= drone["max_battery"] or self.pitstop_target.get(did) == here_hub["id"]:
                if drone["battery"] < min(drone["max_battery"], direct_need + 1.0):
                    return {"type": "CHARGE", "drone_id": did, "hub_id": here_hub["id"], "debug_label": "pitstop"}

        ps_hid = self.pitstop_target.get(did)
        if ps_hid is not None and ps_hid in hubs_by_id:
            ph = hubs_by_id[ps_hid]
            l_chk = Navigator.exact_rollout_leg(drone["x"], drone["y"], ph["x"], ph["y"], HUB_DOCK_RADIUS, drone["drone_class"], drone["payload_weight"], tick, winds_seq, storms_seq, nfzs, 38, True, fcache=fcache)
            if not l_chk.reached or l_chk.battery * CFG["RTB_SAFETY_MULT"] + 3.5 > drone["battery"] or not EnergyManager.hub_is_powered_at(ps_hid, tick + l_chk.ticks, blackouts):
                ps_hid = None
                self.pitstop_target.pop(did, None)

        if ps_hid is None:
            best_mid: tuple[float, str] | None = None
            for h in hubs:
                if here_hub is not None and h["id"] == here_hub["id"]:
                    continue
                lh = Navigator.exact_rollout_leg(drone["x"], drone["y"], h["x"], h["y"], HUB_DOCK_RADIUS, drone["drone_class"], drone["payload_weight"], tick, winds_seq, storms_seq, nfzs, 35, True, fcache=fcache)
                if not lh.reached or lh.battery * CFG["RTB_SAFETY_MULT"] + CFG["RTB_BATT_MARGIN"] > drone["battery"]:
                    continue
                if not EnergyManager.hub_is_powered_at(h["id"], tick + lh.ticks, blackouts):
                    continue
                sc_h = distance(h["x"], h["y"], target_o["x"], target_o["y"]) + 0.5 * lh.battery
                if best_mid is None or sc_h < best_mid[0]:
                    best_mid = (sc_h, h["id"])
            if best_mid is not None:
                ps_hid = best_mid[1]
                self.pitstop_target[did] = ps_hid
            else:
                rtb_h, rtb_leg = EnergyManager.best_recovery_hub(
                    drone["x"], drone["y"], drone["drone_class"], drone["payload_weight"], tick, hubs, blackouts, winds_seq, storms_seq, nfzs, True, True, fcache=fcache
                )
                if not rtb_leg.reached or drone["battery"] < rtb_leg.battery + 1.5:
                    rtb_h, _ = EnergyManager.best_recovery_hub(
                        drone["x"], drone["y"], drone["drone_class"], drone["payload_weight"], tick, hubs, blackouts, winds_seq, storms_seq, nfzs, False, True, fcache=fcache
                    )
                ps_hid = rtb_h["id"]

        ps_hub = hubs_by_id[ps_hid]
        if distance(drone["x"], drone["y"], ps_hub["x"], ps_hub["y"]) <= HUB_DOCK_RADIUS:
            if drone["battery"] < drone["max_battery"] - 0.1 and EnergyManager.hub_is_powered_at(ps_hid, tick, blackouts):
                return {"type": "CHARGE", "drone_id": did, "hub_id": ps_hid, "debug_label": "pitstop"}
            if drone["cargo"] and drone["battery"] >= drone["max_battery"] - 0.1:
                self.pitstop_target.pop(did, None)
                return {"type": "UNLOAD", "drone_id": did, "hub_id": ps_hid, "order_ids": list(drone["cargo"]), "debug_label": "ps_unload"}
            return {"type": "IDLE", "drone_id": did, "debug_label": "pitstop"}
        ex, ey = PhysicsTwin.safe_hub_target(drone["x"], drone["y"], ps_hub["x"], ps_hub["y"], nfzs, tick)
        return self._safe_move_or_rtb(drone, ex, ey, state, winds_seq, storms_seq, "pitstop", is_rtb=True, fcache=fcache)

    def decide(self, state: dict[str, Any]) -> list[dict[str, Any]]:
        """Main per-tick decision pipeline."""
        self._update_trackers(state)
        tick, hubs = state["tick"], state["hubs"]
        hubs_by_id = {h["id"]: h for h in hubs}
        orders_by_id = {o["id"]: o for o in state["orders"]}
        available = [o for o in state["orders"] if o["status"] == "AVAILABLE"]
        blackouts, nfzs = state["hub_blackouts"], state["no_fly_zones"]
        tpw_est, est_orders = self._estimate_tpw_and_orders(tick)
        alpha_pad = self._compute_alpha_pad(state)
        alive_n = max(1, sum(1 for d in state["drones"] if not d["crashed"]))
        lambda_tick = 0.17 + 0.11 * clamp01(len(available) / max(1.0, 2.5 * alive_n))

        winds_seq, storms_seq = PhysicsTwin.precompute_forecast(
            tick, state["wind"], state["wind_forecast"], state["storms"], self.first_warn_ticks, horizon=20
        )
        fcache = ForecastCache(tick, winds_seq, storms_seq, nfzs, hubs, max_ticks=self.max_ticks)

        actions_by_drone: dict[str, dict[str, Any]] = {}
        claimed_orders: set[str] = set()

        # 1. Committed LOADED drones
        idle_drones: list[dict[str, Any]] = []
        for d in state["drones"]:
            if d["crashed"]:
                continue
            if d["cargo"]:
                actions_by_drone[d["id"]] = self._decide_loaded_drone(d, orders_by_id, state, winds_seq, storms_seq, fcache)
            else:
                idle_drones.append(d)

        # 2. TSPN Opportunistic Recon Grazing (empty airborne courier graze + dedicated edge-graze fallback)
        if CFG["ENABLE_RECON"] and state["recon_zones"] and (self.max_ticks - 1) - tick >= 18:
            grazing_rz_ids: set[str] = set()
            for rz in state["recon_zones"]:
                rzx, rzy = rz["x"], rz["y"]
                best_rz: tuple[float, dict[str, Any], float, float, str] | None = None
                for d in idle_drones:
                    if d["id"] in actions_by_drone:
                        continue
                    sr = max(10.0, d["sensor_radius"] - 12.0)
                    d_rz = distance(d["x"], d["y"], rzx, rzy)
                    tx, ty = PhysicsTwin.edge_target(d["x"], d["y"], rzx, rzy, sr)
                    leg_rz = Navigator.fast_estimate_leg(d["x"], d["y"], rzx, rzy, sr, d["drone_class"], 0.0, winds_seq[0], storms_seq[0], nfzs, tick)
                    _rh, rec_leg = EnergyManager.best_recovery_hub(leg_rz.end_x, leg_rz.end_y, d["drone_class"], 0.0, tick + leg_rz.ticks, hubs, blackouts, winds_seq, storms_seq, nfzs, True, False, fcache=fcache)
                    if d["battery"] < leg_rz.battery + rec_leg.battery + CFG["PLAN_BATT_MARGIN"]:
                        continue
                    is_graze = d_rz <= d["sensor_radius"] + 70.0 and d["drone_class"] == "SCOUT"
                    cost = leg_rz.ticks + (0.0 if d["drone_class"] == "SCOUT" else 12.0) - (6.0 if is_graze else 0.0)
                    lbl_r = "rz_graze" if is_graze else "rz_scan"
                    if best_rz is None or cost < best_rz[0]:
                        best_rz = (cost, d, tx, ty, lbl_r)
                if best_rz is not None:
                    _, d_sel, tx, ty, lbl_r = best_rz
                    actions_by_drone[d_sel["id"]] = self._safe_move_or_rtb(d_sel, tx, ty, state, winds_seq, storms_seq, lbl_r, is_rtb=False, fcache=fcache)
                    grazing_rz_ids.add(rz["id"])

        # 3. Empty drone dispatch: Global Hungarian seed matching + class affinity + deadhead curb
        class_rank = {"HEAVY": 0, "RUNNER": 1, "SCOUT": 2}
        unassigned = sorted(
            [d for d in idle_drones if d["id"] not in actions_by_drone],
            key=lambda d: (class_rank.get(d["drone_class"], 2), -d["battery"], d["id"]),
        )
        charge_queues: dict[str, list[dict[str, Any]]] = {h["id"]: [] for h in hubs}
        for d in state["drones"]:
            act = actions_by_drone.get(d["id"])
            if act is not None and act["type"] == "CHARGE":
                charge_queues[act["hub_id"]].append(d)

        avail_by_hub: dict[str, list[dict[str, Any]]] = {h["id"]: [] for h in hubs}
        for o in available:
            avail_by_hub.setdefault(o["hub_id"], []).append(o)
        for hid in avail_by_hub:
            avail_by_hub[hid].sort(key=lambda o: (-PRIORITY_WEIGHTS.get(o["priority"], 1.0), -o["base_reward"], o["deadline_tick"], round(o["x"], 2), round(o["y"], 2), round(o["weight"], 2)))

        here_hub_by_did: dict[str, dict[str, Any] | None] = {}
        for d in unassigned:
            here_hub_by_did[d["id"]] = next((h for h in hubs if distance(d["x"], d["y"], h["x"], h["y"]) <= HUB_DOCK_RADIUS), None)

        has_fast_courier = any(not d["crashed"] and d["drone_class"] in ("SCOUT", "RUNNER") for d in state["drones"])
        any_heavy_orders_global = any(o["weight"] > 7.5 for o in available)
        heavy_at_hub = {hid: any(o["weight"] > 7.5 for o in ol) for hid, ol in avail_by_hub.items()}
        mid_at_hub = {hid: any(4.0 < o["weight"] <= 7.5 for o in ol) for hid, ol in avail_by_hub.items()}

        # Build bounded deterministic candidate order pool (geometrically canonical -> ID-rename invariant)
        cand_orders: list[dict[str, Any]] = []
        seen_coids: set[str] = set()
        for o in sorted([x for x in available if x["weight"] > 7.5],
                        key=lambda x: (-PRIORITY_WEIGHTS.get(x["priority"], 1.0), -x["base_reward"], x["deadline_tick"], round(x["x"], 2), round(x["y"], 2))):
            if len(cand_orders) < 16 and o["id"] not in seen_coids:
                cand_orders.append(o)
                seen_coids.add(o["id"])
        per_hub_cap = max(6, 28 // max(1, len(hubs)))
        canon_hids = [h["id"] for h in sorted(hubs, key=lambda h: (-int(h["charge_pads"]), round(h["x"], 2), round(h["y"], 2)))]
        for hid in canon_hids:
            h_list = avail_by_hub.get(hid, [])
            take = h_list[:per_hub_cap]
            if CFG["ENABLE_ENDGAME"] and tick >= self.max_ticks - 25 and len(h_list) > per_hub_cap:
                hx, hy = hubs_by_id[hid]["x"], hubs_by_id[hid]["y"]
                take = take + sorted(h_list[per_hub_cap:], key=lambda o: (distance(hx, hy, o["x"], o["y"]), round(o["x"], 2), round(o["y"], 2)))[:3]
            for o in take:
                if o["id"] not in seen_coids and len(cand_orders) < 40:
                    cand_orders.append(o)
                    seen_coids.add(o["id"])

        matched_plan_by_did: dict[str, SortiePlan | None] = {d["id"]: None for d in unassigned}
        local_seeds_by_did: dict[str, list[SortiePlan]] = {d["id"]: [] for d in unassigned}

        if CFG["ENABLE_HUNGARIAN"] and unassigned and cand_orders:
            n_d = len(unassigned)
            m_o = len(cand_orders)
            plans_mat: list[list[SortiePlan | None]] = [[None] * m_o for _ in range(n_d)]
            adj_val: list[list[float]] = [[-1.0] * m_o for _ in range(n_d)]

            for i, d in enumerate(unassigned):
                did = d["id"]
                dcls = d["drone_class"]
                here_h = here_hub_by_did[did]
                here_powered = here_h is not None and EnergyManager.hub_is_powered_at(here_h["id"], tick, blackouts)
                prev_seek = self.seek_target_hub.get(did)
                has_local_heavy = here_h is not None and heavy_at_hub.get(here_h["id"], False)
                nearest_pow_d = 1e9
                if here_h is None:
                    for hh in hubs:
                        if EnergyManager.hub_is_powered_at(hh["id"], tick, blackouts):
                            dh = distance(d["x"], d["y"], hh["x"], hh["y"])
                            if dh < nearest_pow_d:
                                nearest_pow_d = dh

                for j, o in enumerate(cand_orders):
                    if o["weight"] > d["max_payload"] + 1e-6:
                        continue
                    oh = hubs_by_id[o["hub_id"]]
                    is_local = here_h is not None and oh["id"] == here_h["id"]
                    is_cross = here_h is not None and not is_local
                    # Deadhead curb for docked cross-hub chases
                    if is_cross:
                        if here_powered and o["priority"] == "STANDARD":
                            if distance(here_h["x"], here_h["y"], oh["x"], oh["y"]) > 0.75 * self.avg_hub_dist or d["battery"] < 0.70 * d["max_battery"]:
                                continue
                        if dcls == "SCOUT":
                            if here_powered and d["battery"] < 0.50 * d["max_battery"]:
                                continue
                            if not EnergyManager.hub_is_powered_at(oh["id"], tick, blackouts) and o["priority"] == "STANDARD":
                                continue

                    p1 = self._evaluate_sortie(d, oh, [o], state, winds_seq, storms_seq, tpw_est, est_orders, False, fcache=fcache, alpha_pad=alpha_pad)
                    if p1 is None:
                        continue
                    plans_mat[i][j] = p1
                    if is_local and p1.pitstop_hub_id is None:
                        local_seeds_by_did[did].append(p1)

                    v = p1.score_rate
                    # Powered-hub demand continuation bonus when ending at a different powered hub
                    if p1.recovery_hub_id != oh["id"] and EnergyManager.hub_is_powered_at(p1.recovery_hub_id, tick + p1.total_ticks, blackouts):
                        v += 0.03 * min(1.0, len(avail_by_hub.get(p1.recovery_hub_id, [])) / 4.0)
                    # Class & perishable affinity
                    if o["weight"] > 7.5:
                        v *= 1.50
                    elif dcls == "HEAVY":
                        if has_local_heavy or any_heavy_orders_global:
                            v *= 0.62 if has_local_heavy else 0.78
                        if o["perishable"] and has_fast_courier:
                            v *= 0.72
                    elif dcls == "RUNNER":
                        if o["weight"] > 4.0:
                            v *= 1.18
                        elif mid_at_hub.get(oh["id"], False):
                            v *= 0.88
                    # Airborne hysteresis (>= 12%) and distant-hub deadhead friction
                    if here_h is None:
                        if prev_seek == oh["id"]:
                            v *= 1.14
                        if o["priority"] == "STANDARD" and distance(d["x"], d["y"], oh["x"], oh["y"]) > nearest_pow_d + 140.0:
                            v *= 0.80
                    # Docked cross-hub deadhead friction
                    if is_cross:
                        if here_powered:
                            v *= 0.78
                        if o["priority"] == "STANDARD" and v < 0.24:
                            continue
                    adj_val[i][j] = v

            # VROOM-style bounded Regret-2 urgency bonus (never collapses to INF on single-HEAVY orders)
            for j in range(m_o):
                best_i, best_v, sec_v = -1, -1.0, -1.0
                compat_cnt = 0
                for i in range(n_d):
                    vij = adj_val[i][j]
                    if vij > 0.0:
                        compat_cnt += 1
                        if vij > best_v:
                            sec_v = best_v
                            best_v = vij
                            best_i = i
                        elif vij > sec_v:
                            sec_v = vij
                if best_i >= 0:
                    if compat_cnt == 1:
                        adj_val[best_i][j] += 0.10 * best_v
                    else:
                        adj_val[best_i][j] += 0.15 * min(0.35 * best_v, best_v - sec_v)

            # Build n_d x (m_o + n_d) cost matrix padded with STAY/CHARGE dummy columns
            big_cost = 1e6
            cost_mat: list[list[float]] = []
            for i, d in enumerate(unassigned):
                here_h = here_hub_by_did[d["id"]]
                row = [-adj_val[i][j] if adj_val[i][j] > 0.0 else big_cost for j in range(m_o)]
                dummy_row = [big_cost] * n_d
                stay_floor = 0.0
                if here_h is not None and EnergyManager.hub_is_powered_at(here_h["id"], tick, blackouts) and d["battery"] < 0.45 * d["max_battery"]:
                    stay_floor = -0.05
                dummy_row[i] = stay_floor
                cost_mat.append(row + dummy_row)

            assignment = hungarian_min_cost(cost_mat)
            for i, j in enumerate(assignment):
                if 0 <= j < m_o and plans_mat[i][j] is not None and adj_val[i][j] > 0.0:
                    matched_plan_by_did[unassigned[i]["id"]] = plans_mat[i][j]

        global_matched_oids: set[str] = {
            p.order_ids[0] for p in matched_plan_by_did.values() if p is not None and p.order_ids
        }

        batch_eval_budget = [240]
        for d in unassigned:
            did = d["id"]
            here_hub = here_hub_by_did[did]
            best_plan: SortiePlan | None = matched_plan_by_did.get(did)
            local_seeds = local_seeds_by_did.get(did, [])

            # Directional 2..4-order Clarke-Wright batch expansion with Lagrangian net surplus (pruned <=4! TSP)
            best_single_local = best_plan if (here_hub is not None and best_plan is not None and best_plan.hub_id == here_hub["id"]) else None
            if (CFG["ENABLE_BATCHING"] and local_seeds and batch_eval_budget[0] > 0
                    and here_hub is not None and best_plan is not None
                    and best_plan.hub_id == here_hub["id"] and best_plan.pitstop_hub_id is None):
                protected_claims = claimed_orders | (global_matched_oids - {best_plan.order_ids[0]})
                local_seeds.sort(key=lambda sp: -sp.score_rate)
                seed_cap = 1 if len(unassigned) >= 10 else 2
                seed_cands = [sp for sp in local_seeds if sp.order_ids[0] not in protected_claims][:seed_cap]
                if len(unassigned) < 10 and d["drone_class"] in ("RUNNER", "HEAVY"):
                    seed_ids = {sp.order_ids[0] for sp in seed_cands}
                    for sp in local_seeds:
                        if sp.order_ids[0] not in seed_ids and sp.order_ids[0] not in protected_claims and orders_by_id[sp.order_ids[0]]["weight"] <= 0.60 * d["max_payload"]:
                            seed_cands.append(sp)
                            break
                best_batch = self._expand_directional_batch(
                    d, here_hub, best_plan, avail_by_hub.get(here_hub["id"], []),
                    protected_claims, orders_by_id, state, winds_seq, storms_seq,
                    tpw_est, est_orders, fcache, alpha_pad, lambda_tick, batch_eval_budget,
                )
                for seed_p in seed_cands:
                    if seed_p is best_plan or batch_eval_budget[0] <= 0:
                        continue
                    exp_p = self._expand_directional_batch(
                        d, here_hub, seed_p, avail_by_hub.get(here_hub["id"], []),
                        protected_claims, orders_by_id, state, winds_seq, storms_seq,
                        tpw_est, est_orders, fcache, alpha_pad, lambda_tick, batch_eval_budget,
                    )
                    if exp_p.score_rate > best_batch.score_rate:
                        best_batch = exp_p
                best_plan = best_batch

            # Exact verification of local sortie before LOAD / CHARGE (batch must beat exact single-order seed)
            if best_plan is not None and here_hub is not None and best_plan.hub_id == here_hub["id"]:
                seq_objs = [orders_by_id[oid] for oid in best_plan.order_ids]
                ver = self._evaluate_sortie(d, here_hub, seq_objs, state, winds_seq, storms_seq, tpw_est, est_orders, True, fcache=fcache, alpha_pad=alpha_pad)
                while ver is None and len(seq_objs) > 1:
                    seq_objs = seq_objs[:-1]
                    ver = self._evaluate_sortie(d, here_hub, seq_objs, state, winds_seq, storms_seq, tpw_est, est_orders, True, fcache=fcache, alpha_pad=alpha_pad)
                if ver is not None and len(ver.order_ids) > 1 and best_single_local is not None:
                    s_obj = [orders_by_id[best_single_local.order_ids[0]]]
                    ver_s = self._evaluate_sortie(d, here_hub, s_obj, state, winds_seq, storms_seq, tpw_est, est_orders, True, fcache=fcache, alpha_pad=alpha_pad)
                    if ver_s is not None:
                        surp_b = ver.total_pts - lambda_tick * ver.eff_time
                        surp_s = ver_s.total_pts - lambda_tick * ver_s.eff_time
                        extra_chg_ticks = max(0.0, (ver.req_battery - d["battery"]) / CHARGE_RATE_PER_TICK)
                        s_ready = ver_s.req_battery <= d["battery"]
                        if (ver.ontime_count < ver_s.ontime_count
                                or surp_b <= surp_s
                                or (s_ready and extra_chg_ticks > 3.0)):
                            ver = ver_s
                best_plan = ver

            if best_plan is not None:
                if here_hub is not None and best_plan.hub_id == here_hub["id"]:
                    self.seek_target_hub.pop(did, None)
                    if d["battery"] >= best_plan.req_battery:
                        for oid in best_plan.order_ids:
                            claimed_orders.add(oid)
                        actions_by_drone[did] = {"type": "LOAD", "drone_id": did, "hub_id": here_hub["id"], "order_ids": best_plan.order_ids, "debug_label": best_plan.label}
                        continue
                    if EnergyManager.hub_is_powered_at(here_hub["id"], tick, blackouts):
                        if did in EnergyManager.predict_pad_winners(here_hub["id"], hubs_by_id, blackouts, tick, charge_queues[here_hub["id"]] + [d]):
                            charge_queues[here_hub["id"]].append(d)
                            actions_by_drone[did] = {"type": "CHARGE", "drone_id": did, "hub_id": here_hub["id"], "debug_label": "charge_p"}
                            continue
                else:
                    th = hubs_by_id[best_plan.hub_id]
                    leg_h = Navigator.fast_estimate_leg(d["x"], d["y"], th["x"], th["y"], HUB_DOCK_RADIUS, d["drone_class"], 0.0, winds_seq[0], storms_seq[0], nfzs, tick)
                    if d["battery"] >= leg_h.battery + CFG["RTB_BATT_MARGIN"]:
                        self.seek_target_hub[did] = th["id"]
                        for oid in best_plan.order_ids:
                            claimed_orders.add(oid)
                        ex, ey = PhysicsTwin.safe_hub_target(d["x"], d["y"], th["x"], th["y"], nfzs, tick)
                        actions_by_drone[did] = self._safe_move_or_rtb(d, ex, ey, state, winds_seq, storms_seq, f"seek_{th['id']}", is_rtb=False, fcache=fcache)
                        continue

            self.seek_target_hub.pop(did, None)

            if here_hub is not None:
                powered_here = EnergyManager.hub_is_powered_at(here_hub["id"], tick, blackouts)
                stop_topup = CFG["ENABLE_ENDGAME"] and tick >= self._eg_stop_topup()
                if not stop_topup and powered_here and d["battery"] < d["max_battery"] - 0.5:
                    if did in EnergyManager.predict_pad_winners(here_hub["id"], hubs_by_id, blackouts, tick, charge_queues[here_hub["id"]] + [d]):
                        charge_queues[here_hub["id"]].append(d)
                        actions_by_drone[did] = {"type": "CHARGE", "drone_id": did, "hub_id": here_hub["id"], "debug_label": "top_up"}
                        continue
                if not stop_topup and not powered_here and d["battery"] < 0.70 * d["max_battery"]:
                    alt_hubs = [h for h in hubs if h["id"] != here_hub["id"]]
                    if alt_hubs:
                        alt_h, alt_leg = EnergyManager.best_recovery_hub(d["x"], d["y"], d["drone_class"], 0.0, tick, alt_hubs, blackouts, winds_seq, storms_seq, nfzs, True, True, fcache=fcache)
                        if alt_leg.reached and d["battery"] >= alt_leg.battery + CFG["RTB_BATT_MARGIN"]:
                            ex, ey = PhysicsTwin.edge_target(d["x"], d["y"], alt_h["x"], alt_h["y"], CFG["HUB_EDGE_DIST"])
                            actions_by_drone[did] = self._safe_move_or_rtb(d, ex, ey, state, winds_seq, storms_seq, "evac_chg", is_rtb=True, fcache=fcache)
                            continue
                actions_by_drone[did] = {"type": "IDLE", "drone_id": did, "debug_label": "dock_idle"}
            else:
                if CFG["ENABLE_ENDGAME"] and tick >= self._eg_start():
                    h_res = self._endgame_hover_reserve(d["x"], d["y"], tick, state)
                    any_h, any_leg = EnergyManager.best_recovery_hub(d["x"], d["y"], d["drone_class"], 0.0, tick, hubs, blackouts, winds_seq, storms_seq, nfzs, False, True, fcache=fcache)
                    if h_res is not None and d["battery"] >= h_res:
                        hover_burn = max(0, self.max_ticks - tick) * HOVER_DRAIN
                        dock_burn = any_leg.battery if any_leg.reached else 1e9
                        if not any_leg.reached or d["battery"] < any_leg.battery + 1.5 or hover_burn <= dock_burn:
                            actions_by_drone[did] = {"type": "IDLE", "drone_id": did, "debug_label": "end_hover"}
                            continue
                    if tick >= self.max_ticks - 22 and any_leg.reached:
                        ex, ey = PhysicsTwin.safe_hub_target(d["x"], d["y"], any_h["x"], any_h["y"], nfzs, tick)
                        actions_by_drone[did] = self._safe_move_or_rtb(d, ex, ey, state, winds_seq, storms_seq, "rtb_end", is_rtb=True, fcache=fcache)
                        continue
                rtb_h, rtb_leg = EnergyManager.best_recovery_hub(d["x"], d["y"], d["drone_class"], 0.0, tick, hubs, blackouts, winds_seq, storms_seq, nfzs, True, True, fcache=fcache)
                if not rtb_leg.reached or d["battery"] < rtb_leg.battery + 1.5:
                    rtb_h, _ = EnergyManager.best_recovery_hub(d["x"], d["y"], d["drone_class"], 0.0, tick, hubs, blackouts, winds_seq, storms_seq, nfzs, False, True, fcache=fcache)
                ex, ey = PhysicsTwin.safe_hub_target(d["x"], d["y"], rtb_h["x"], rtb_h["y"], nfzs, tick)
                actions_by_drone[did] = self._safe_move_or_rtb(d, ex, ey, state, winds_seq, storms_seq, "rtb_safe", is_rtb=True, fcache=fcache)

        return sanitize_actions([actions_by_drone[d["id"]] for d in state["drones"] if d["id"] in actions_by_drone], state)
