"""Testy sterowania: kontroler (joystick), przestrzeń robocza, robot dry-run, cały łańcuch."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gesture_arm import config as C                                    # noqa: E402
from gesture_arm.controller import TeleopController, axis_speed       # noqa: E402
from gesture_arm.gestures import Gesture                               # noqa: E402
from gesture_arm.kinematics import (cylindrical_pose, cylindrical_to_cartesian,  # noqa: E402
                                    limit_velocity)
from gesture_arm.pipeline import Pipeline                              # noqa: E402
from gesture_arm.robot import DryRunRobot                              # noqa: E402
from synthetic import hand                                             # noqa: E402

DT = 1 / 30
G = Gesture


def run(ctrl, seq, t0=0.0):
    """seq: lista (n_hands, gest, palm) na kolejne klatki"""
    t, evs, cmd = t0, [], None
    for n, g, p in seq:
        cmd, e = ctrl.update(t, n, g, p)
        evs += e
        t += DT
    return cmd, evs, t


# ---------------------------------------------------------------- joystick
def test_axis_speed_deadzone_and_saturation():
    assert axis_speed(0.03, 0.04, 0.2, 80) == 0
    assert axis_speed(0.5, 0.04, 0.2, 80) == 80
    assert axis_speed(-0.5, 0.04, 0.2, 80) == -80
    assert 0 < axis_speed(0.10, 0.04, 0.2, 80) < 40     # expo: małe wychylenie = wolno


def test_starts_in_stop_with_zero_velocity():
    cmd, _ = TeleopController().update(0.0, 0, G.NO_HAND, None)
    assert cmd.stop and cmd.state == "STOP" and cmd.v_z_mm_s == 0


def test_engaging_anywhere_does_not_move():
    c = TeleopController()
    cmd, _, _ = run(c, [(1, G.OPEN_PALM, (0.9, 0.2, 0.3))] * 30)
    assert cmd.state == "MOVE"
    assert (cmd.v_theta_dps, cmd.v_r_mm_s, cmd.v_z_mm_s, cmd.v_yaw_dps) == (0, 0, 0, 0)


def test_move_axes_and_ramp():
    c = TeleopController()
    _, _, t = run(c, [(1, G.OPEN_PALM, (0.5, 0.5, 0.3))] * 3)
    cmd, _, _ = run(c, [(1, G.OPEN_PALM, (0.5, 0.2, 0.3))] * 60, t)     # dłoń w górę
    assert cmd.v_z_mm_s == pytest.approx(C.MAX_Z_MM_S * C.Z_DIRECTION)
    assert cmd.v_theta_dps == 0 and cmd.v_r_mm_s == 0
    c2 = TeleopController()
    _, _, t = run(c2, [(1, G.OPEN_PALM, (0.5, 0.5, 0.3))] * 3)
    cmd, _, _ = run(c2, [(1, G.OPEN_PALM, (0.5, 0.2, 0.3))], t)          # 1 klatka
    assert 0 < abs(cmd.v_z_mm_s) <= C.MAX_LIN_ACC * DT + 1e-9            # rampa


def test_depth_controls_reach_and_right_rotates():
    c = TeleopController()
    _, _, t = run(c, [(1, G.OPEN_PALM, (0.5, 0.5, 0.3))] * 3)
    cmd, _, _ = run(c, [(1, G.OPEN_PALM, (0.8, 0.5, 0.3 * math.e ** 0.5))] * 60, t)
    assert cmd.v_r_mm_s == pytest.approx(C.MAX_R_MM_S * C.R_DIRECTION)
    assert cmd.v_theta_dps == pytest.approx(C.MAX_THETA_DPS * C.THETA_DIRECTION)


def test_pinky_rotates_tool_only():
    c = TeleopController()
    _, _, t = run(c, [(1, G.PINKY, (0.5, 0.5, 0.3))] * 3)
    cmd, _, _ = run(c, [(1, G.PINKY, (0.8, 0.1, 0.5))] * 60, t)
    assert cmd.state == "TOOL" and cmd.v_yaw_dps == pytest.approx(C.MAX_YAW_DPS * C.YAW_DIRECTION)
    assert cmd.v_z_mm_s == 0 and cmd.v_r_mm_s == 0 and cmd.v_theta_dps == 0


def test_fist_holds_and_decelerates_to_zero():
    c = TeleopController()
    _, _, t = run(c, [(1, G.OPEN_PALM, (0.5, 0.5, 0.3))] * 3)
    _, _, t = run(c, [(1, G.OPEN_PALM, (0.5, 0.2, 0.3))] * 30, t)
    cmd, _, _ = run(c, [(1, G.FIST, (0.3, 0.8, 0.3))] * 30, t)
    assert cmd.state == "HOLD" and cmd.v_z_mm_s == 0 and cmd.gripper == 0


def test_index_hold_toggles_gripper_once():
    c = TeleopController()
    _, evs, t = run(c, [(1, G.INDEX, (0.5, 0.5, 0.3))] * int(2.0 / DT))
    assert sum(e.startswith("CHWYTAK") for e in evs) == 1 and c.gripper == 1
    _, _, t = run(c, [(1, G.OPEN_PALM, (0.5, 0.5, 0.3))] * 5, t)
    _, evs, _ = run(c, [(1, G.INDEX, (0.5, 0.5, 0.3))] * int(0.7 / DT), t)
    assert "CHWYTAK -> OTWÓRZ" in evs and c.gripper == 0


def test_short_index_does_not_toggle():
    c = TeleopController()
    run(c, [(1, G.INDEX, (0.5, 0.5, 0.3))] * int(0.3 / DT))
    assert c.gripper == 0


def test_watchdog_and_two_hands_stop():
    c = TeleopController()
    _, _, t = run(c, [(1, G.OPEN_PALM, (0.5, 0.5, 0.3))] * 5)
    cmd, _, t2 = run(c, [(0, G.OPEN_PALM, None)] * 9, t)
    assert not cmd.stop
    cmd, evs, _ = run(c, [(0, G.NO_HAND, None)] * 3, t2)
    assert cmd.stop and any("NO_HAND" in e for e in evs)
    c = TeleopController()
    _, _, t = run(c, [(1, G.OPEN_PALM, (0.5, 0.5, 0.3))] * 5)
    cmd, evs, _ = run(c, [(2, G.UNKNOWN, None)] * 5, t)
    assert cmd.stop and any("TWO_HANDS" in e for e in evs)


def test_home_once():
    c = TeleopController()
    _, evs, _ = run(c, [(1, G.V, (0.5, 0.5, 0.3))] * int(2.0 / DT))
    assert sum(e.startswith("HOME") for e in evs) == 1


# ---------------------------------------------------------------- przestrzeń
def test_cylindrical_to_cartesian_tangent_and_radial():
    pose = [0.0, 300.0, 200.0, 180, 0, 90]          # theta = 90°
    vx, vy, vz, wx, wy, wz = cylindrical_to_cartesian(10, 0, 0, 10, pose)
    assert vx == pytest.approx(-300 * math.radians(10)) and vy == pytest.approx(0, abs=1e-9)
    vx, vy, *_ = cylindrical_to_cartesian(0, 50, 0, 0, pose)
    assert vx == pytest.approx(0, abs=1e-9) and vy == pytest.approx(50)
    assert (wx, wy, wz) == (0, 0, 10)


def test_limits_stop_outward_allow_inward():
    lo, hi = C.Z_LIMITS_MM
    pose = [250, 0, hi, 180, 0, 0]
    (vt, vr, vz, vy), clipped = limit_velocity(0, 0, 50, 0, pose)
    assert vz == 0 and clipped == ["z"]
    (_, _, vz, _), clipped = limit_velocity(0, 0, -50, 0, pose)
    assert vz == -50 and clipped == []
    pose = [C.R_LIMITS_MM[0] + C.SOFT_ZONE_MM / 2, 0, 200, 180, 0, 0]   # w strefie zwalniania
    (_, vr, _, _), _ = limit_velocity(0, -80, 0, 0, pose)
    assert vr == pytest.approx(-40)


def test_yaw_limit_also_blocks_base_rotation_when_following():
    pose = [250, 0, 200, 180, 0, C.YAW_LIMITS_DEG[1]]
    (vt, _, _, vyaw), clipped = limit_velocity(20, 0, 0, 0, pose)
    assert vt == 0 and vyaw == 0 and "theta" in clipped


# ---------------------------------------------------------------- robot dry-run
def test_dry_robot_velocity_expires_like_real_duration():
    r = DryRunRobot()
    r.update(0.0)
    r.send_velocity([0, 0, 10, 0, 0, 0], 0.0)
    r.update(0.2)
    assert r.pose[2] == pytest.approx(C.HOME_POSE[2] + 2.0)
    r.update(1.0)                                   # brak nowych komend
    assert r.v == [0.0] * 6


# ---------------------------------------------------------------- cały łańcuch
def go(p, h, n, t, events):
    rec = None
    for _ in range(n):
        rec, e = p.step(h if isinstance(h, list) else [h], t)
        events.extend(e)
        t += DT
    return rec, t


def test_pipeline_scenario_moves_robot_and_respects_limits():
    robot = DryRunRobot()
    p = Pipeline(robot=robot)
    ev, t = [], 0.0
    z0 = robot.pose[2]
    _, t = go(p, hand("OPEN_PALM", center=(0.5, 0.6)), 10, t, ev)          # zaczepienie
    rec, t = go(p, hand("OPEN_PALM", center=(0.5, 0.3)), 45, t, ev)        # dłoń w górę
    assert rec["robot"]["cyl"]["z"] > z0 + 20
    rec, t = go(p, hand("OPEN_PALM", center=(0.5, 0.3)), 200, t, ev)       # trzyma w górze
    assert rec["robot"]["cyl"]["z"] <= C.Z_LIMITS_MM[1] + 1                 # granica
    assert any(e == "LIMIT przestrzeni: z" for e in ev)
    rec, t = go(p, hand("FIST", center=(0.2, 0.8)), 20, t, ev)              # sprzęgło
    z_hold = rec["robot"]["cyl"]["z"]
    rec, t = go(p, hand("FIST", center=(0.8, 0.2)), 20, t, ev)
    assert rec["robot"]["cyl"]["z"] == pytest.approx(z_hold, abs=0.5)
    rec, t = go(p, hand("INDEX"), 25, t, ev)
    assert robot.gripper_closed
    rec, t = go(p, hand("V"), 55, t, ev)
    assert robot.home_count == 1 and rec["robot"]["pose"][:3] == C.HOME_POSE[:3]
    rec, t = go(p, [], 15, t, ev)
    assert rec["cmd"]["stop"] and rec["robot"]["v_cart"] == [0.0] * 6


def test_pipeline_no_jump_after_hand_returns():
    robot = DryRunRobot()
    p = Pipeline(robot=robot)
    ev, t = [], 0.0
    _, t = go(p, hand("OPEN_PALM", center=(0.5, 0.6)), 10, t, ev)
    _, t = go(p, [], 20, t, ev)                                              # STOP
    before = cylindrical_pose(robot.get_pose())
    _, t = go(p, hand("OPEN_PALM", center=(0.15, 0.2)), 40, t, ev)          # wraca daleko
    after = cylindrical_pose(robot.get_pose())
    assert all(abs(a - b) < 0.5 for a, b in zip(before, after))
