"""Pierwszy ruch robota z Raspberry — bez kamery i bez gestów.

    python first_motion.py

Kolejno, każdy krok po potwierdzeniu Enterem:
  1. jazda do HOME_POSE z prędkością HOME_SPEED_MM_S (tryb 0),
  2. chwytak: otwórz, zamknij, otwórz,
  3. tryb 5: 1 s w górę z prędkością 20 mm/s, potem 1 s w dół,
  4. tryb 5: obrót ramienia +10°/s przez 1 s i z powrotem
     (te same funkcje, których używa sterowanie gestami).
Po każdym kroku wypisuje pozycję — porównajcie z tym, co widać.
"""
import time

from gesture_arm.kinematics import cylindrical_pose, cylindrical_to_cartesian
from gesture_arm.robot import RobotError, XArmRobot


def show(robot, label):
    th, r, z, yaw = cylindrical_pose(robot.get_pose())
    print(f"  {label}: theta={th:+.1f}°  r={r:.1f} mm  z={z:.1f} mm  yaw={yaw:+.1f}°")


def hold_velocity(robot, cyl_v, seconds, rate_hz=30):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        v6 = cylindrical_to_cartesian(*cyl_v, robot.get_pose())
        robot.send_velocity(v6, time.monotonic())
        time.sleep(1 / rate_hz)
    robot.stop()
    time.sleep(0.5)


def main():
    robot = XArmRobot()
    robot.connect()
    print(robot.info())
    if input("Ktoś trzyma rękę przy przycisku awaryjnym? Wpisz TAK: ").strip().upper() != "TAK":
        robot.close()
        return
    try:
        input("[1] Enter = jazda do HOME"); robot.go_home(); show(robot, "HOME")
        input("[2] Enter = test chwytaka")
        for closed in (False, True, False):
            robot.set_gripper(closed); time.sleep(1.0)
        input("[3] Enter = 1 s w górę, 1 s w dół (20 mm/s)")
        show(robot, "przed"); hold_velocity(robot, (0, 0, 20, 0), 1.0); show(robot, "góra")
        hold_velocity(robot, (0, 0, -20, 0), 1.0); show(robot, "dół")
        input("[4] Enter = obrót ramienia +10°/s przez 1 s i z powrotem")
        hold_velocity(robot, (10, 0, 0, 10), 1.0); show(robot, "+10°")
        hold_velocity(robot, (-10, 0, 0, -10), 1.0); show(robot, "powrót")
        print("Gotowe. Jeśli kierunki się nie zgadzają z oczekiwanymi, popraw znaki *_DIRECTION w config.py.")
    except RobotError as e:
        print("BŁĄD ROBOTA:", e)
    finally:
        robot.close()


if __name__ == "__main__":
    main()
