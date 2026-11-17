"""Jedna klatka przez cały łańcuch — bez kamery i bez MediaPipe.

  dłonie (lista HandObservation) -> cechy -> gest surowy -> histereza
  -> filtr One Euro -> kontroler -> serwa (dry-run) -> rekord do logu

Oddzielone od main.py, żeby dało się to testować syntetycznymi dłońmi
i odtwarzać nagrania offline.
"""
from __future__ import annotations

from . import config as C
from .controller import TeleopController
from .features import HandObservation, compute_features
from .filters import OneEuroFilter
from .gestures import Gesture, GestureDebouncer, classify
from .servo import ArmServos


class Pipeline:
    def __init__(self, controller: TeleopController | None = None,
                 servos: ArmServos | None = None, mirrored: bool = C.MIRROR):
        self.controller = controller or TeleopController()
        self.servos = servos or ArmServos()
        self.debouncer = GestureDebouncer()
        self.euro_x = OneEuroFilter(C.EURO_MIN_CUTOFF_HZ, C.EURO_BETA, C.EURO_D_CUTOFF_HZ)
        self.euro_y = OneEuroFilter(C.EURO_MIN_CUTOFF_HZ, C.EURO_BETA, C.EURO_D_CUTOFF_HZ)
        self.mirrored = mirrored
        self._prev_t: float | None = None
        self._had_hand = False

    def step(self, hands: list[HandObservation], t: float) -> tuple[dict, list[str]]:
        n_total = len(hands)
        if C.OPERATOR_HAND != "any":
            hands = [h for h in hands if h.handedness == C.OPERATOR_HAND]
        # bezpieczeństwo liczy WSZYSTKIE dłonie, sterowanie tylko operatora
        n_ctrl = n_total if n_total >= 2 else len(hands)

        feats = compute_features(hands[0], self.mirrored) if n_ctrl == 1 else None
        raw = classify(feats) if n_ctrl <= 1 else Gesture.UNKNOWN
        stable = self.debouncer.update(raw, t)

        x_f = y_f = None
        if feats is not None:
            if not self._had_hand:            # dłoń wróciła: zacznij filtr od nowa,
                self.euro_x.reset()           # inaczej "dojeżdżałby" ze starego
                self.euro_y.reset()           # miejsca = fałszywy ruch
            x_f = self.euro_x(feats.palm_x, t)
            y_f = self.euro_y(feats.palm_y, t)
        self._had_hand = feats is not None

        cmd, events = self.controller.update(t, n_ctrl, stable, x_f)
        dt = 0.0 if self._prev_t is None else t - self._prev_t
        self._prev_t = t
        servo_state = self.servos.update(cmd, dt)
        if cmd.stop:
            self.controller.sync_actual(servo_state["base"]["actual"])

        rec = {
            "t": t,
            "n_hands": n_total,
            "raw": raw.value,
            "gesture": stable.value,
            "cmd": cmd.to_dict(),
            "servo": servo_state,
            "events": events,
        }
        if feats is not None:
            rec["hand"] = {
                "handedness": feats.handedness, "score": feats.score,
                "bends": feats.bends, "thumb_out": feats.thumb_out_ratio,
                "v_spread": feats.v_spread_deg, "palm_facing": feats.palm_facing,
                "palm_x": feats.palm_x, "palm_y": feats.palm_y,
                "palm_x_f": x_f, "palm_y_f": y_f, "palm_size": feats.palm_size_norm,
            }
        return rec, events
