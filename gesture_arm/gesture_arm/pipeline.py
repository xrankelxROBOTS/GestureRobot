"""Jedna klatka przez cały łańcuch — bez kamery i bez MediaPipe.

  dłonie -> cechy -> gest surowy -> histereza -> filtr One Euro
  -> kontroler (prędkości cylindryczne) -> limity przestrzeni
  -> prędkość X/Y/Z/obrót -> robot (dry-run albo AR4 EDU) -> rekord do logu
"""
from __future__ import annotations

import math

from . import config as C
from .controller import TeleopController
from .features import HandObservation, compute_features
from .filters import OneEuroFilter
from .gestures import Gesture, GestureDebouncer, classify
from .kinematics import cylindrical_pose, cylindrical_to_cartesian, limit_velocity
from .robot import DryRunRobot


def _euro():
    return OneEuroFilter(C.EURO_MIN_CUTOFF_HZ, C.EURO_BETA, C.EURO_D_CUTOFF_HZ)


class Pipeline:
    def __init__(self, robot=None, controller: TeleopController | None = None,
                 mirrored: bool = C.MIRROR, aspect: float = C.FRAME_WIDTH / C.FRAME_HEIGHT):
        self.robot = robot or DryRunRobot()
        self.controller = controller or TeleopController()
        self.debouncer = GestureDebouncer()
        self.f_x, self.f_y, self.f_s = _euro(), _euro(), _euro()
        self.mirrored, self.aspect = mirrored, aspect
        self._had_hand = False
        self._clipped: set[str] = set()

    def step(self, hands: list[HandObservation], t: float) -> tuple[dict, list[str]]:
        n_total = len(hands)
        if C.OPERATOR_HAND != "any":
            hands = [h for h in hands if h.handedness == C.OPERATOR_HAND]
        n_ctrl = n_total if n_total >= 2 else len(hands)     # bezpieczeństwo liczy wszystkie

        feats = compute_features(hands[0], self.mirrored, self.aspect) if n_ctrl == 1 else None
        raw = classify(feats) if n_ctrl <= 1 else Gesture.UNKNOWN
        stable = self.debouncer.update(raw, t)

        palm = None
        if feats is not None:
            if not self._had_hand:          # dłoń wróciła: filtry od nowa (bez fałszywego ruchu)
                for f in (self.f_x, self.f_y, self.f_s):
                    f.reset()
            palm = (self.f_x(feats.palm_x, t), self.f_y(feats.palm_y, t),
                    math.exp(self.f_s(math.log(max(feats.palm_size_norm, 1e-6)), t)))
        self._had_hand = feats is not None

        cmd, events = self.controller.update(t, n_ctrl, stable, palm)

        self.robot.update(t)
        if cmd.home:
            self.robot.go_home()
            self.controller.reset_motion()
        if cmd.gripper_changed:
            self.robot.set_gripper(cmd.gripper == 1)

        pose = self.robot.get_pose()
        if cmd.home:
            v6, clipped = [0.0] * 6, []
        else:
            (vt, vr, vz, vyaw), clipped = limit_velocity(
                cmd.v_theta_dps, cmd.v_r_mm_s, cmd.v_z_mm_s, cmd.v_yaw_dps, pose)
            v6 = cylindrical_to_cartesian(vt, vr, vz, vyaw, pose)
        self.robot.send_velocity(v6, t)

        for ax in sorted(set(clipped) - self._clipped):
            events.append(f"LIMIT przestrzeni: {ax}")
        self._clipped = set(clipped)

        theta, r, z, yaw = cylindrical_pose(pose)
        rec = {
            "t": t, "n_hands": n_total, "raw": raw.value, "gesture": stable.value,
            "cmd": cmd.to_dict(),
            "robot": {"pose": pose, "cyl": {"theta": theta, "r": r, "z": z, "yaw": yaw},
                      "v_cart": v6, "clipped": clipped},
            "events": events,
        }
        if feats is not None:
            rec["hand"] = {
                "handedness": feats.handedness, "score": feats.score,
                "bends": feats.bends, "thumb_out": feats.thumb_out_ratio,
                "v_spread": feats.v_spread_deg, "palm_facing": feats.palm_facing,
                "palm_x": feats.palm_x, "palm_y": feats.palm_y, "palm_size": feats.palm_size_norm,
                "palm_f": palm, "anchor": self.controller.anchor,
            }
        return rec, events
