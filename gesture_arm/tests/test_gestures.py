import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gesture_arm import config as C                       # noqa: E402
from gesture_arm.features import compute_features         # noqa: E402
from gesture_arm.filters import OneEuroFilter             # noqa: E402
from gesture_arm.gestures import Gesture, GestureDebouncer, classify  # noqa: E402
from synthetic import PART, POSES, hand, make_hand, random_rotation  # noqa: E402

DT = 1 / 30


# ---------------------------------------------------------------- gesty
@pytest.mark.parametrize("pose", list(POSES))
def test_classify_each_pose(pose):
    assert classify(compute_features(hand(pose))) == Gesture(pose)


@pytest.mark.parametrize("pose", list(POSES))
def test_classify_invariant_to_3d_rotation(pose):
    rng = np.random.default_rng(1)
    for _ in range(20):
        h = hand(pose, rotation=random_rotation(rng))
        assert classify(compute_features(h)) == Gesture(pose)


def test_half_bent_finger_is_unknown():
    assert classify(compute_features(make_hand(middle=PART))) == Gesture.UNKNOWN


def test_v_with_fingers_together_is_unknown():
    h = hand("V", splay=(0.0, 0.0, 4.0, 10.0))
    assert classify(compute_features(h)) == Gesture.UNKNOWN


def test_no_hand():
    assert classify(None) == Gesture.NO_HAND


def test_palm_facing_sign():
    assert compute_features(hand("OPEN_PALM")).palm_facing is True
    assert compute_features(hand("OPEN_PALM", flip_x=True)).palm_facing is False


def test_palm_center_does_not_move_when_making_fist():
    a = compute_features(hand("OPEN_PALM"))
    b = compute_features(hand("FIST"))
    assert abs(a.palm_x - b.palm_x) < 1e-9 and abs(a.palm_y - b.palm_y) < 1e-9


# ---------------------------------------------------------------- histereza
def test_debounce_ignores_single_frame_glitch():
    d = GestureDebouncer(confirm_s=0.12)
    t = 0.0
    for _ in range(10):
        d.update(Gesture.OPEN_PALM, t); t += DT
    assert d.stable == Gesture.OPEN_PALM
    d.update(Gesture.FIST, t); t += DT          # 1 zła klatka
    for _ in range(5):
        d.update(Gesture.OPEN_PALM, t); t += DT
    assert d.stable == Gesture.OPEN_PALM


def test_debounce_accepts_after_confirm_time():
    d = GestureDebouncer(confirm_s=0.12)
    t = 0.0
    seen_at = None
    for i in range(20):
        if d.update(Gesture.FIST, t) == Gesture.FIST and seen_at is None:
            seen_at = t
        t += DT
    assert seen_at is not None and 0.12 <= seen_at <= 0.12 + 2 * DT


# ---------------------------------------------------------------- filtr
def test_one_euro_reduces_jitter_and_converges():
    rng = np.random.default_rng(0)
    f = OneEuroFilter(C.EURO_MIN_CUTOFF_HZ, C.EURO_BETA, C.EURO_D_CUTOFF_HZ)
    raw = 0.5 + rng.normal(0, 0.003, 300)
    out = [f(x, i * DT) for i, x in enumerate(raw)]
    assert np.std(out[50:]) < 0.5 * np.std(raw[50:])
    f.reset()
    out = [f(0.0 if i < 10 else 0.3, i * DT) for i in range(60)]
    assert abs(out[-1] - 0.3) < 0.01


def test_palm_size_grows_when_hand_closer():
    far = compute_features(hand("OPEN_PALM", scale=2.0)).palm_size_norm
    near = compute_features(hand("OPEN_PALM", scale=2.6)).palm_size_norm
    assert near == pytest.approx(far * 1.3, rel=1e-6)
