"""Logika sterowania: (gest + pozycja dłoni) -> ArmCommand (prędkości).

Sterowanie to WIRTUALNY JOYSTICK: w chwili rozpoczęcia gestu jazdy
zapamiętujemy, gdzie jest dłoń (kotwica). Prędkość robota zależy od tego,
jak daleko dłoń odjechała od kotwicy. Dłoń przy kotwicy = robot stoi.
Dzięki temu początek gestu nigdy nie rusza robota, a przy powrocie
dłoni do kadru nic nie skacze.

Maszyna stanów:
    STOP — brak dłoni > WATCHDOG_S albo dwie dłonie. Prędkość -> 0.
    IDLE — dłoń jest, ale gest nic nie steruje (UNKNOWN, INDEX, V...).
    HOLD — pięść: robot stoi, można przełożyć rękę („sprzęgło”).
    MOVE — otwarta dłoń: lewo/prawo = obrót ramienia, góra/dół = wysokość,
           bliżej/dalej od kamery = wysięg.
    TOOL — mały palec: lewo/prawo = obrót chwytaka.
Chwytak i HOME to zdarzenia, nie stany (INDEX trzymany 0,5 s / V 1,5 s).
"""
from __future__ import annotations

import math

from . import config as C
from .command import ArmCommand
from .gestures import Gesture

AXES = ("theta", "r", "z", "yaw")


def axis_speed(d: float, dead: float, full: float, vmax: float, expo: float = C.EXPO) -> float:
    """Wychylenie -> prędkość: strefa martwa, potem krzywa do vmax."""
    a = abs(d)
    if a <= dead:
        return 0.0
    u = min(1.0, (a - dead) / (full - dead))
    return math.copysign(vmax * u ** expo, d)


class TeleopController:
    def __init__(self, watchdog_s=C.WATCHDOG_S, two_hands_s=C.TWO_HANDS_S,
                 home_hold_s=C.HOME_HOLD_S, grip_hold_s=C.GRIP_TOGGLE_HOLD_S):
        self.watchdog_s, self.two_hands_s = watchdog_s, two_hands_s
        self.home_hold_s, self.grip_hold_s = home_hold_s, grip_hold_s
        self.g_move = Gesture(C.MOVE_GESTURE)
        self.g_tool = Gesture(C.TOOL_GESTURE)
        self.g_hold = Gesture(C.HOLD_GESTURE)
        self.g_grip = Gesture(C.GRIP_TOGGLE_GESTURE)
        self.g_home = Gesture(C.HOME_GESTURE)

        self.state = "STOP"
        self.gripper = 0
        self.seq = 0
        self.v = dict.fromkeys(AXES, 0.0)
        self.anchor: tuple[float, float, float] | None = None
        self._last_seen = -math.inf
        self._two_since: float | None = None
        self._prev_t: float | None = None
        self._home_since: float | None = None
        self._home_done = False
        self._grip_since: float | None = None
        self._grip_done = False

    # ------------------------------------------------------------------
    def _targets(self, palm) -> dict:
        tgt = dict.fromkeys(AXES, 0.0)
        if self.anchor is None or palm is None:
            return tgt
        x0, y0, s0 = self.anchor
        x, y, s = palm
        if self.state == "MOVE":
            tgt["theta"] = C.THETA_DIRECTION * axis_speed(x - x0, C.LATERAL_DEAD, C.LATERAL_FULL, C.MAX_THETA_DPS)
            tgt["z"] = C.Z_DIRECTION * axis_speed(y0 - y, C.LATERAL_DEAD, C.LATERAL_FULL, C.MAX_Z_MM_S)
            if s > 0 and s0 > 0:
                tgt["r"] = C.R_DIRECTION * axis_speed(math.log(s / s0), C.DEPTH_DEAD, C.DEPTH_FULL, C.MAX_R_MM_S)
        elif self.state == "TOOL":
            tgt["yaw"] = C.YAW_DIRECTION * axis_speed(x - x0, C.LATERAL_DEAD, C.LATERAL_FULL, C.MAX_YAW_DPS)
        return tgt

    def update(self, t: float, n_hands: int, gesture: Gesture,
               palm: tuple[float, float, float] | None) -> tuple[ArmCommand, list[str]]:
        """palm = (x, y, rozmiar) środka dłoni po filtrze, albo None."""
        events: list[str] = []
        dt = 0.0 if self._prev_t is None else min(max(t - self._prev_t, 0.0), 0.1)
        self._prev_t = t

        if n_hands >= 1:
            self._last_seen = t
        if n_hands >= 2:
            self._two_since = t if self._two_since is None else self._two_since
        else:
            self._two_since = None

        # --- 1. stan ---------------------------------------------------
        reason = None
        if t - self._last_seen > self.watchdog_s:
            reason = "NO_HAND"
        elif self._two_since is not None and t - self._two_since >= self.two_hands_s:
            reason = "TWO_HANDS"
        one_hand = n_hands == 1 and palm is not None

        if reason:
            new_state = "STOP"
        elif one_hand and gesture == self.g_move:
            new_state = "MOVE"
        elif one_hand and gesture == self.g_tool:
            new_state = "TOOL"
        elif one_hand and gesture == self.g_hold:
            new_state = "HOLD"
        else:
            new_state = "IDLE"

        if new_state != self.state:
            extra = f" ({reason})" if new_state == "STOP" else ""
            events.append(f"STAN {self.state} -> {new_state}{extra}")
            self.anchor = palm if new_state in ("MOVE", "TOOL") else None
            self.state = new_state

        # --- 2. prędkości z rampą -------------------------------------
        tgt = self._targets(palm if one_hand else None)
        for ax in AXES:
            acc = C.MAX_LIN_ACC if ax in ("r", "z") else C.MAX_ANG_ACC
            step = acc * dt
            self.v[ax] += max(-step, min(step, tgt[ax] - self.v[ax]))

        # --- 3. chwytak: INDEX trzymany GRIP_TOGGLE_HOLD_S -> przełącz --
        grip_changed = False
        if self.state != "STOP" and one_hand and gesture == self.g_grip:
            if self._grip_since is None:
                self._grip_since = t
            if not self._grip_done and t - self._grip_since >= self.grip_hold_s:
                self.gripper = 1 - self.gripper
                self._grip_done, grip_changed = True, True
                events.append("CHWYTAK -> " + ("ZAMKNIJ" if self.gripper else "OTWÓRZ"))
        else:
            self._grip_since, self._grip_done = None, False

        # --- 4. HOME: V trzymane HOME_HOLD_S ---------------------------
        home = False
        if self.state != "STOP" and one_hand and gesture == self.g_home:
            if self._home_since is None:
                self._home_since = t
            if not self._home_done and t - self._home_since >= self.home_hold_s:
                home, self._home_done = True, True
                self.v = dict.fromkeys(AXES, 0.0)
                events.append("HOME (V przytrzymane)")
        else:
            self._home_since, self._home_done = None, False

        self.seq += 1
        cmd = ArmCommand(t=t, seq=self.seq, state=self.state,
                         stop=self.state == "STOP", home=home,
                         v_theta_dps=round(self.v["theta"], 3), v_r_mm_s=round(self.v["r"], 3),
                         v_z_mm_s=round(self.v["z"], 3), v_yaw_dps=round(self.v["yaw"], 3),
                         gripper=self.gripper, gripper_changed=grip_changed)
        return cmd, events

    def reset_motion(self) -> None:
        """Po HOME albo błędzie: zero prędkości, nowa kotwica przy następnym geście."""
        self.v = dict.fromkeys(AXES, 0.0)
        self.anchor = None
        if self.state in ("MOVE", "TOOL"):
            self.state = "IDLE"
