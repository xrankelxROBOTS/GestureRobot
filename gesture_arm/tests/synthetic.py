"""Generator syntetycznych dłoni (21 punktów) do testów — bez kamery.

Układ jak w obrazie: x w prawo, y w dół, z = głębia (mniejsze = bliżej
kamery). Prawa dłoń na odbitym obrazie, wnętrzem do kamery, palce w górę.
"""
from __future__ import annotations

import numpy as np

from gesture_arm.features import HandObservation

MCP = {"index": (-0.030, -0.085), "middle": (-0.010, -0.090),
       "ring": (0.010, -0.085), "pinky": (0.030, -0.075)}
SEG = (0.045, 0.025, 0.020)
EXT = (5.0, 5.0, 5.0)        # zgięcia MCP, PIP, DIP [°]
FOLD = (70.0, 100.0, 60.0)
PART = (30.0, 40.0, 30.0)
START = {"index": 0, "middle": 1, "ring": 2, "pinky": 3}


def _finger(mcp_xy, angles, splay_deg):
    pts = [np.array([mcp_xy[0], mcp_xy[1], 0.0])]
    phi = np.radians(splay_deg)
    theta = 0.0
    for seg, a in zip(SEG, angles):
        theta += np.radians(a)
        d = np.array([np.sin(phi) * np.cos(theta), -np.cos(phi) * np.cos(theta), -np.sin(theta)])
        pts.append(pts[-1] + seg * d)
    return pts  # MCP, PIP, DIP, TIP


def make_hand(index=EXT, middle=EXT, ring=EXT, pinky=EXT, thumb_out=True,
              splay=(-8.0, 0.0, 4.0, 10.0), center=(0.5, 0.6), scale=2.0,
              handedness="Right", flip_x=False, rotation=None) -> HandObservation:
    w = np.zeros((21, 3))
    w[1] = (-0.025, -0.020, 0.0)
    if thumb_out:
        w[2], w[3], w[4] = (-0.045, -0.040, 0), (-0.062, -0.052, 0), (-0.080, -0.060, 0)
    else:
        w[2], w[3], w[4] = (-0.035, -0.045, -0.01), (-0.025, -0.060, -0.025), (-0.015, -0.060, -0.030)
    for k, (name, ang) in enumerate(zip(("index", "middle", "ring", "pinky"),
                                         (index, middle, ring, pinky))):
        pts = _finger(MCP[name], ang, splay[k])
        w[5 + 4 * k: 9 + 4 * k] = pts
    if flip_x:
        w[:, 0] *= -1
    norm = np.zeros((21, 3))
    norm[:, 0] = center[0] + w[:, 0] * scale
    norm[:, 1] = center[1] + w[:, 1] * scale
    world = w - w.mean(axis=0)
    if rotation is not None:
        world = world @ rotation.T
    return HandObservation(norm=norm, world=world, handedness=handedness, score=0.95)


POSES = {
    "OPEN_PALM": dict(),
    "FIST": dict(index=FOLD, middle=FOLD, ring=FOLD, pinky=FOLD, thumb_out=False),
    "INDEX": dict(middle=FOLD, ring=FOLD, pinky=FOLD, thumb_out=False),
    "PINKY": dict(index=FOLD, middle=FOLD, ring=FOLD, thumb_out=False),
    "V": dict(ring=FOLD, pinky=FOLD, thumb_out=False, splay=(-12.0, 8.0, 4.0, 10.0)),
}


def hand(pose: str, **kw) -> HandObservation:
    return make_hand(**{**POSES[pose], **kw})


def random_rotation(rng) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))
