"""Logika sterowania: zamienia (gest + pozycja dłoni) na ArmCommand.

Maszyna stanów:
    STOP   — brak dłoni > WATCHDOG_S albo dwie dłonie. Ramię stoi tam,
             gdzie jest. Chwytak NIE otwiera się (nie upuszczamy klocka).
    IDLE   — dłoń jest, ale gest nie steruje obrotem ("sprzęgło rozłączone").
    ROTATE — gest z ROTATE_GESTURES: poziomy ruch dłoni obraca podstawę.

Obrót jest WZGLĘDNY (jak myszka): liczy się przesunięcie dłoni od
poprzedniej klatki, nie jej bezwzględne miejsce w kadrze. Dzięki temu
robot nie skacze, gdy dłoń wraca do kadru w innym miejscu.
"""
from __future__ import annotations

import math

from . import config as C
from .command import ArmCommand
from .gestures import Gesture


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


class TeleopController:
    def __init__(self,
                 rotate_gestures=C.ROTATE_GESTURES,
                 grip_close=C.GRIP_CLOSE_GESTURES,
                 grip_open=C.GRIP_OPEN_GESTURES,
                 home_gesture=C.HOME_GESTURE,
                 gain_deg=C.BASE_GAIN_DEG_PER_FRAME,
                 direction=C.BASE_DIRECTION,
                 watchdog_s=C.WATCHDOG_S,
                 two_hands_s=C.TWO_HANDS_S,
                 home_hold_s=C.HOME_HOLD_S,
                 base_limits=(C.JOINTS["base"]["min_deg"], C.JOINTS["base"]["max_deg"]),
                 base_home=C.JOINTS["base"]["home_deg"]):
        self.rotate_gestures = {Gesture(g) for g in rotate_gestures}
        self.grip_close = {Gesture(g) for g in grip_close}
        self.grip_open = {Gesture(g) for g in grip_open}
        self.home_gesture = Gesture(home_gesture)
        self.gain, self.direction = gain_deg, direction
        self.watchdog_s, self.two_hands_s, self.home_hold_s = watchdog_s, two_hands_s, home_hold_s
        self.base_min, self.base_max = base_limits
        self.base_home = base_home

        self.state = "STOP"            # start zawsze w bezpiecznym stanie
        self.stop_reason = "START"
        self.base_target = float(base_home)
        self.gripper = 0.0
        self.seq = 0
        self._last_seen = -math.inf
        self._two_since: float | None = None
        self._prev_x: float | None = None
        self._home_since: float | None = None
        self._home_done = False
        self._at_limit = False

    # ------------------------------------------------------------------
    def update(self, t: float, n_hands: int, gesture: Gesture,
               palm_x: float | None) -> tuple[ArmCommand, list[str]]:
        events: list[str] = []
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

        one_hand = n_hands == 1 and palm_x is not None
        if reason:
            new_state = "STOP"
        elif one_hand and gesture in self.rotate_gestures:
            new_state = "ROTATE"
        else:
            new_state = "IDLE"

        if new_state != self.state:
            extra = f" ({reason})" if new_state == "STOP" else ""
            events.append(f"STAN {self.state} -> {new_state}{extra}")
            if new_state == "ROTATE":
                self._prev_x = palm_x          # kotwica: od tego miejsca liczymy ruch
            self.state = new_state
        self.stop_reason = reason

        # --- 2. obrót podstawy ----------------------------------------
        if self.state == "ROTATE" and one_hand:
            dx = palm_x - self._prev_x
            self._prev_x = palm_x
            raw = self.base_target + self.direction * self.gain * dx
            self.base_target = _clamp(raw, self.base_min, self.base_max)
            at_limit = raw != self.base_target
            if at_limit and not self._at_limit:
                events.append(f"LIMIT obrotu {self.base_target:+.0f}°")
            self._at_limit = at_limit

        # --- 3. chwytak (stan zapamiętany, zmienia się tylko na gest) --
        if self.state != "STOP" and n_hands == 1:
            if gesture in self.grip_close and self.gripper != 1.0:
                self.gripper = 1.0
                events.append("CHWYTAK -> ZAMKNIJ")
            elif gesture in self.grip_open and self.gripper != 0.0:
                self.gripper = 0.0
                events.append("CHWYTAK -> OTWÓRZ")

        # --- 4. powrót do bazy (V trzymane HOME_HOLD_S) ----------------
        home = False
        if self.state != "STOP" and n_hands == 1 and gesture == self.home_gesture:
            if self._home_since is None:
                self._home_since = t
            if not self._home_done and t - self._home_since >= self.home_hold_s:
                home, self._home_done = True, True
                self.base_target = float(self.base_home)
                events.append("HOME (V przytrzymane)")
        else:
            self._home_since, self._home_done = None, False

        self.seq += 1
        cmd = ArmCommand(t=t, seq=self.seq, state=self.state,
                         stop=self.state == "STOP", home=home,
                         base_deg=round(self.base_target, 2), gripper=self.gripper)
        return cmd, events

    def sync_actual(self, base_actual_deg: float) -> None:
        """Wołane w STOP: cel := faktyczna pozycja. Bez tego po powrocie
        dłoni robot DOJECHAŁBY do starego celu sprzed zatrzymania."""
        if self.state == "STOP":
            self.base_target = float(base_actual_deg)
