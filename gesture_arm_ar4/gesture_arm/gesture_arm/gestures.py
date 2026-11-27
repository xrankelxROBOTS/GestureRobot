"""Klasyfikacja gestu (na pojedynczej klatce) + histereza czasowa."""
from __future__ import annotations

from enum import Enum

from . import config as C
from .features import HandFeatures


class Gesture(str, Enum):
    NO_HAND = "NO_HAND"
    OPEN_PALM = "OPEN_PALM"
    FIST = "FIST"
    INDEX = "INDEX"      # palec wskazujący (etap 4: ruch chwytaka r/z)
    PINKY = "PINKY"      # mały palec (alternatywny gest obrotu z planu v3)
    V = "V"              # powrót do bazy po 1,5 s
    UNKNOWN = "UNKNOWN"  # coś pomiędzy — robot nic nie robi

    def __str__(self) -> str:  # ładne logi
        return self.value


E, F, P = "E", "F", "P"  # extended / folded / partial

# kolejność palców: wskazujący, środkowy, serdeczny, mały
_PATTERNS = {
    (E, E, E, E): Gesture.OPEN_PALM,
    (F, F, F, F): Gesture.FIST,
    (E, F, F, F): Gesture.INDEX,
    (F, F, F, E): Gesture.PINKY,
    (E, E, F, F): Gesture.V,
}


def finger_state(bend_deg: float,
                 ext_max: float = C.FINGER_EXTENDED_MAX_DEG,
                 fold_min: float = C.FINGER_FOLDED_MIN_DEG) -> str:
    if bend_deg <= ext_max:
        return E
    if bend_deg >= fold_min:
        return F
    return P


def classify(f: HandFeatures | None) -> Gesture:
    """Gest z jednej klatki. Celowo surowy: bez pamięci, bez wygładzania."""
    if f is None:
        return Gesture.NO_HAND
    pattern = tuple(finger_state(f.bends[k]) for k in ("index", "middle", "ring", "pinky"))
    g = _PATTERNS.get(pattern, Gesture.UNKNOWN)
    if g is Gesture.OPEN_PALM and C.OPEN_PALM_REQUIRES_THUMB and f.thumb_out_ratio < C.THUMB_OUT_RATIO:
        return Gesture.UNKNOWN
    if g is Gesture.V and f.v_spread_deg < C.V_MIN_SPREAD_DEG:
        return Gesture.UNKNOWN
    return g


class GestureDebouncer:
    """Histereza czasowa: nowy gest jest przyjmowany dopiero, gdy trwa
    nieprzerwanie `confirm_s` sekund. Pojedyncze błędne klatki są ignorowane.
    """

    def __init__(self, confirm_s: float = C.GESTURE_CONFIRM_S):
        self.confirm_s = confirm_s
        self.stable = Gesture.NO_HAND
        self.stable_since = 0.0
        self._candidate: Gesture | None = None
        self._candidate_since = 0.0

    def update(self, raw: Gesture, t: float) -> Gesture:
        if raw == self.stable:
            self._candidate = None
        elif raw != self._candidate:
            self._candidate, self._candidate_since = raw, t
        elif t - self._candidate_since >= self.confirm_s:
            self.stable, self.stable_since = raw, t
            self._candidate = None
        return self.stable
