import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gesture_arm import config as C                       # noqa: E402
from gesture_arm.command import ArmCommand                # noqa: E402
from gesture_arm.controller import TeleopController       # noqa: E402
from gesture_arm.features import compute_features         # noqa: E402
from gesture_arm.filters import OneEuroFilter             # noqa: E402
from gesture_arm.gestures import Gesture, GestureDebouncer, classify  # noqa: E402
from gesture_arm.pipeline import Pipeline                  # noqa: E402
from gesture_arm.servo import ArmServos, us_to_ticks       # noqa: E402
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


# ---------------------------------------------------------------- kontroler
def run(ctrl, seq, t0=0.0):
    """seq: lista (n_hands, gesture, palm_x) na kolejne klatki"""
    t, evs, cmd = t0, [], None
    for n, g, x in seq:
        cmd, e = ctrl.update(t, n, g, x)
        evs += e
        t += DT
    return cmd, evs, t


def test_starts_in_stop():
    cmd, _ = TeleopController().update(0.0, 0, Gesture.NO_HAND, None)
    assert cmd.stop and cmd.state == "STOP"


def test_open_palm_rotates_relative_and_ignores_start_position():
    c = TeleopController()
    cmd, _, t = run(c, [(1, Gesture.OPEN_PALM, 0.8)] * 5)   # dłoń z boku kadru
    assert cmd.state == "ROTATE" and cmd.base_deg == 0      # brak skoku
    xs = np.linspace(0.8, 0.9, 10)
    cmd, _, _ = run(c, [(1, Gesture.OPEN_PALM, x) for x in xs], t)
    assert cmd.base_deg == pytest.approx(C.BASE_GAIN_DEG_PER_FRAME * 0.1, abs=0.05)


def test_fist_closes_gripper_and_freezes_rotation():
    c = TeleopController()
    cmd, _, t = run(c, [(1, Gesture.OPEN_PALM, 0.5)] * 3 + [(1, Gesture.OPEN_PALM, 0.55)])
    before = cmd.base_deg
    cmd, evs, _ = run(c, [(1, Gesture.FIST, 0.5 + 0.02 * i) for i in range(10)], t)
    assert cmd.gripper == 1.0 and "CHWYTAK -> ZAMKNIJ" in evs
    assert cmd.base_deg == before and cmd.state == "IDLE"


def test_fist_can_rotate_when_configured():
    c = TeleopController(rotate_gestures=("OPEN_PALM", "FIST"))
    cmd, _, t = run(c, [(1, Gesture.OPEN_PALM, 0.5)] * 3)
    cmd, _, _ = run(c, [(1, Gesture.FIST, 0.5 + 0.01 * i) for i in range(11)], t)
    assert cmd.gripper == 1.0 and cmd.base_deg == pytest.approx(30, abs=0.05)


def test_watchdog_stop_after_300ms_not_before():
    c = TeleopController()
    _, _, t = run(c, [(1, Gesture.OPEN_PALM, 0.5)] * 5)
    cmd, _, t2 = run(c, [(0, Gesture.OPEN_PALM, None)] * 9, t)   # ~0.27 s
    assert not cmd.stop
    cmd, evs, _ = run(c, [(0, Gesture.NO_HAND, None)] * 3, t2)
    assert cmd.stop and any("NO_HAND" in e for e in evs)


def test_two_hands_stop():
    c = TeleopController()
    _, _, t = run(c, [(1, Gesture.OPEN_PALM, 0.5)] * 5)
    cmd, evs, _ = run(c, [(2, Gesture.UNKNOWN, None)] * 5, t)
    assert cmd.stop and any("TWO_HANDS" in e for e in evs)


def test_home_once_after_v_hold():
    c = TeleopController()
    _, _, t = run(c, [(1, Gesture.OPEN_PALM, 0.5 + 0.01 * i) for i in range(10)])
    assert c.base_target != 0
    frames = int(1.7 / DT)
    _, evs, _ = run(c, [(1, Gesture.V, 0.5)] * frames, t)
    assert sum("HOME" in e for e in evs) == 1 and c.base_target == 0


def test_limit_without_dead_travel():
    c = TeleopController()
    _, _, t = run(c, [(1, Gesture.OPEN_PALM, 0.1)] * 3)
    cmd, evs, t = run(c, [(1, Gesture.OPEN_PALM, x) for x in np.linspace(0.1, 0.95, 30)], t)
    assert cmd.base_deg == C.JOINTS["base"]["max_deg"]
    assert sum("LIMIT" in e for e in evs) == 1
    cmd, _, _ = run(c, [(1, Gesture.OPEN_PALM, 0.95), (1, Gesture.OPEN_PALM, 0.93)], t)
    assert cmd.base_deg < C.JOINTS["base"]["max_deg"]      # od razu wraca


# ---------------------------------------------------------------- serwa
def test_pulse_and_ticks():
    s = ArmServos()
    j = s.joints["base"]
    assert j.pulse_us(0) == pytest.approx(1500)
    assert us_to_ticks(1500) == 307
    assert j.pulse_us(-90) == pytest.approx(500)


def test_ramp_limits_speed_and_clamps():
    s = ArmServos()
    st = s.update(ArmCommand(t=0, seq=1, stop=False, base_deg=500), 0.1)
    assert st["base"]["target"] == C.JOINTS["base"]["max_deg"]
    assert st["base"]["actual"] == pytest.approx(C.JOINTS["base"]["max_speed_dps"] * 0.1)
    st = s.update(ArmCommand(t=0, seq=2, stop=False, base_deg=500), 5.0)   # dt przycięte
    assert st["base"]["actual"] == pytest.approx(2 * C.JOINTS["base"]["max_speed_dps"] * 0.1)


def test_stop_freezes_arm_in_place():
    s = ArmServos()
    s.update(ArmCommand(t=0, seq=1, stop=False, base_deg=60), 0.2)
    a = s.current["base"]
    st = s.update(ArmCommand(t=0, seq=2, stop=True, base_deg=60), 0.2)
    assert st["base"]["actual"] == a


# ---------------------------------------------------------------- całość
def test_pipeline_no_motion_after_stop_and_return():
    """Dłoń znika w trakcie ruchu -> STOP. Po powrocie robot NIE może
    dojechać do starego celu ani skoczyć do nowej pozycji dłoni."""
    p = Pipeline()
    t = 0.0
    for i in range(30):                                   # ruch w prawo
        p.step([hand("OPEN_PALM", center=(0.4 + 0.01 * i, 0.6))], t); t += DT
    for _ in range(15):                                   # dłoń znika na 0.5 s
        rec, _ = p.step([], t); t += DT
    assert rec["cmd"]["stop"]
    frozen = rec["servo"]["base"]["actual"]
    assert rec["cmd"]["base_deg"] == pytest.approx(frozen, abs=0.01)
    for _ in range(30):                                   # wraca w innym miejscu, stoi
        rec, _ = p.step([hand("OPEN_PALM", center=(0.2, 0.5))], t); t += DT
    assert rec["cmd"]["state"] == "ROTATE"
    assert rec["servo"]["base"]["actual"] == pytest.approx(frozen, abs=0.5)


def test_pipeline_full_scenario_events():
    p = Pipeline()
    t, events = 0.0, []

    def go(h, n):
        nonlocal t
        rec = None
        for _ in range(n):
            rec, e = p.step(h if isinstance(h, list) else [h], t)
            events.extend(e); t += DT
        return rec

    go(hand("OPEN_PALM"), 10)
    for i in range(20):
        go(hand("OPEN_PALM", center=(0.5 + 0.005 * i, 0.6)), 1)
    rec = go(hand("OPEN_PALM", center=(0.6, 0.6)), 30)
    assert rec["cmd"]["base_deg"] == pytest.approx(30, abs=1.5)
    rec = go(hand("FIST", center=(0.6, 0.6)), 10)
    assert rec["cmd"]["gripper"] == 1.0
    rec = go(hand("V", center=(0.6, 0.6)), 55)
    assert rec["cmd"]["base_deg"] == 0
    rec = go([hand("OPEN_PALM"), hand("FIST", center=(0.2, 0.5))], 6)
    assert rec["cmd"]["stop"]
    joined = " | ".join(events)
    for needle in ("STOP -> IDLE", "IDLE -> ROTATE", "CHWYTAK -> ZAMKNIJ", "HOME", "TWO_HANDS"):
        assert needle in joined, needle
