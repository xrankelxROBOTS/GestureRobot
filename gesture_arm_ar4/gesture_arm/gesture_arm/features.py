"""Cechy dłoni liczone z 21 punktów MediaPipe.

Numeracja punktów (stała w MediaPipe):
  0 nadgarstek
  1-4   kciuk      (CMC, MCP, IP, czubek)
  5-8   wskazujący (MCP, PIP, DIP, czubek)
  9-12  środkowy
  13-16 serdeczny
  17-20 mały

Dwa zestawy współrzędnych z MediaPipe:
  * norm  — x, y w zakresie 0..1 względem kadru (do POZYCJI dłoni),
  * world — x, y, z w metrach, środek w dłoni (do KSZTAŁTU dłoni:
            kąty w 3D nie zależą od tego, jak daleko jest dłoń
            ani jak jest obrócona).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

WRIST = 0
THUMB = (1, 2, 3, 4)
FINGERS = {
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}
# punkty, które NIE ruszają się przy zaciskaniu palców -> stabilny środek dłoni
PALM_POINTS = (0, 5, 9, 13, 17)

_EPS = 1e-9


def angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    """Kąt między wektorami w stopniach (0 = ten sam kierunek)."""
    cos = float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + _EPS))
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def finger_bend_deg(world: np.ndarray, chain: tuple[int, int, int, int]) -> float:
    """Zgięcie palca = kąt w stawie PIP + kąt w stawie DIP."""
    mcp, pip, dip, tip = (world[i] for i in chain)
    return angle_deg(pip - mcp, dip - pip) + angle_deg(dip - pip, tip - dip)


@dataclass
class HandObservation:
    """Surowy wynik MediaPipe dla jednej dłoni."""
    norm: np.ndarray            # (21, 3)
    world: np.ndarray           # (21, 3)
    handedness: str             # "Left" / "Right"
    score: float


@dataclass
class HandFeatures:
    bends: dict[str, float] = field(default_factory=dict)
    thumb_out_ratio: float = 0.0
    v_spread_deg: float = 0.0
    palm_x: float = 0.0         # środek dłoni w kadrze, 0..1
    palm_y: float = 0.0
    palm_size_norm: float = 0.0  # rozmiar dłoni w kadrze — rośnie, gdy dłoń
                                 # bliżej kamery (steruje wysięgiem robota)
    palm_facing: bool | None = None  # True = wnętrze dłoni do kamery
    handedness: str = "?"
    score: float = 0.0


def compute_features(hand: HandObservation, mirrored: bool = True,
                     aspect: float = 4 / 3) -> HandFeatures:
    w, n = hand.world, hand.norm
    palm_size = float(np.linalg.norm(w[9] - w[WRIST])) + _EPS

    bends = {name: finger_bend_deg(w, chain) for name, chain in FINGERS.items()}
    thumb_out = float(np.linalg.norm(w[THUMB[3]] - w[5])) / palm_size
    v_spread = angle_deg(w[8] - w[5], w[12] - w[9])

    center = n[list(PALM_POINTS), :2].mean(axis=0)
    # Rozmiar dłoni w kadrze = średnia z 4 odcinków dłoni (mniej czuła na
    # przechylenie niż jeden odcinek). x mnożymy przez proporcje kadru,
    # bo x i y są znormalizowane do różnych długości (640 vs 480 px).
    p = n[:, :2] * np.array([aspect, 1.0])
    palm_size_norm = float(np.mean([np.linalg.norm(p[a] - p[b])
                                    for a, b in ((0, 5), (0, 9), (0, 17), (5, 17))]))

    # Normalna dłoni: iloczyn wektorowy (nadgarstek->MCP wskazującego) x
    # (nadgarstek->MCP małego), składowa z w układzie obrazu (y w dół).
    # Dla PRAWEJ dłoni na odbitym obrazie wnętrzem do kamery: z > 0.
    # [KALIBRACJA] potwierdźcie znak na żywo — pole palm_facing jest w logu.
    v1 = n[5, :2] - n[WRIST, :2]
    v2 = n[17, :2] - n[WRIST, :2]
    cross_z = float(v1[0] * v2[1] - v1[1] * v2[0])
    palm_facing = None
    if hand.handedness in ("Left", "Right") and abs(cross_z) > 1e-4:
        right_like = (hand.handedness == "Right") == mirrored
        palm_facing = (cross_z > 0) if right_like else (cross_z < 0)

    return HandFeatures(
        bends=bends,
        thumb_out_ratio=thumb_out,
        v_spread_deg=v_spread,
        palm_x=float(center[0]),
        palm_y=float(center[1]),
        palm_size_norm=palm_size_norm,
        palm_facing=palm_facing,
        handedness=hand.handedness,
        score=hand.score,
    )
