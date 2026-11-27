"""Przestrzeń robocza i zamiana prędkości cylindrycznych na kartezjańskie.

Kinematykę odwrotną (kąty 6 przegubów) liczy sterownik robota — my
podajemy tylko prędkość chwytaka (TCP) w osiach X/Y/Z i obrót wokół Z.
"""
from __future__ import annotations

import math

from . import config as C


def cylindrical_pose(pose) -> tuple[float, float, float, float]:
    """[x, y, z, roll, pitch, yaw] -> (theta°, r mm, z mm, yaw°)."""
    x, y, z, _, _, yaw = pose
    return math.degrees(math.atan2(y, x)), math.hypot(x, y), z, yaw


def soft_limit(v: float, pos: float, lo: float, hi: float, zone: float) -> float:
    """Zwalnia przy granicy, zatrzymuje na niej. Ruch w stronę środka zawsze wolno."""
    if v > 0:
        return v * max(0.0, min(1.0, (hi - pos) / zone))
    if v < 0:
        return v * max(0.0, min(1.0, (pos - lo) / zone))
    return v


def limit_velocity(v_theta, v_r, v_z, v_yaw, pose,
                   yaw_follows_base: bool = C.YAW_FOLLOWS_BASE):
    """Ogranicza prędkości do przestrzeni roboczej. Zwraca prędkości
    (theta, r, z, yaw_całkowity) i listę osi, które są przycinane."""
    theta, r, z, yaw = cylindrical_pose(pose)
    out_t = soft_limit(v_theta, theta, *C.THETA_LIMITS_DEG, C.SOFT_ZONE_DEG)
    out_r = soft_limit(v_r, r, *C.R_LIMITS_MM, C.SOFT_ZONE_MM)
    out_z = soft_limit(v_z, z, *C.Z_LIMITS_MM, C.SOFT_ZONE_MM)
    yaw_total = v_yaw + (out_t if yaw_follows_base else 0.0)
    out_yaw = soft_limit(yaw_total, yaw, *C.YAW_LIMITS_DEG, C.SOFT_ZONE_DEG)
    if yaw_follows_base and yaw_total != 0 and out_yaw != yaw_total and v_theta != 0:
        out_t = 0.0      # chwytak na granicy obrotu — nie obracaj też ramienia
        out_yaw = soft_limit(v_yaw, yaw, *C.YAW_LIMITS_DEG, C.SOFT_ZONE_DEG)
    clipped = [name for name, a, b in (("theta", v_theta, out_t), ("r", v_r, out_r),
                                       ("z", v_z, out_z), ("yaw", yaw_total, out_yaw))
               if abs(a - b) > 1e-9]
    return (out_t, out_r, out_z, out_yaw), clipped


def cylindrical_to_cartesian(v_theta_dps, v_r, v_z, v_yaw_total_dps, pose) -> list[float]:
    """Prędkości cylindryczne -> [vx, vy, vz, wx, wy, wz] dla vc_set_cartesian_velocity.

        vx = v_r·cos θ − r·ω·sin θ,   vy = v_r·sin θ + r·ω·cos θ
    """
    x, y = pose[0], pose[1]
    th = math.atan2(y, x)
    r = math.hypot(x, y)
    w = math.radians(v_theta_dps)
    vx = v_r * math.cos(th) - r * w * math.sin(th)
    vy = v_r * math.sin(th) + r * w * math.cos(th)
    return [vx, vy, v_z, 0.0, 0.0, v_yaw_total_dps]
