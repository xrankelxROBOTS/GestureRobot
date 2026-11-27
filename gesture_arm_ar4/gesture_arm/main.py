"""Sterowanie AR4 EDU gestami z kamery.

    python main.py                         # symulacja robota (dry-run), kamera 0
    python main.py --source nagranie.mp4   # test offline na nagraniu
    python main.py --robot xarm            # PRAWDZIWY robot (192.168.1.153)
    python main.py --robot xarm --headless # na Pi przez SSH, bez okna
    python main.py --record r1.mp4         # dodatkowo nagraj surowy obraz

Klawisze w oknie podglądu:
    q / Esc — koniec (robot staje)
    1..5    — etykieta pokazywanego gestu: 1 OPEN_PALM, 2 FIST, 3 INDEX, 4 PINKY, 5 V
    0       — koniec etykiety (pomiar skuteczności, patrz analyze_log.py)
"""
from __future__ import annotations

import argparse
import time

import cv2

from gesture_arm import config as C
from gesture_arm.logger import SessionLogger
from gesture_arm.pipeline import Pipeline
from gesture_arm.robot import DryRunRobot, RobotError, XArmRobot
from gesture_arm.vision import FrameSource, HandTracker, draw_hand

LABEL_KEYS = {ord("1"): "OPEN_PALM", ord("2"): "FIST", ord("3"): "INDEX",
              ord("4"): "PINKY", ord("5"): "V"}

SAFETY_CHECKLIST = """
=== PRAWDZIWY ROBOT: {ip} ===
Przed startem potwierdź:
  1. W zasięgu ramienia (440 mm + chwytak) nie ma ludzi ani rzeczy, które mogą spaść.
  2. Druga osoba trzyma rękę przy czerwonym przycisku awaryjnym.
  3. W UFACTORY Studio ustawione: granica bezpieczeństwa, ładunek TCP, czułość kolizji >= 3.
  4. Robot pojedzie teraz do HOME {home} z prędkością {speed:.0f} mm/s.
Wpisz TAK, aby kontynuować: """


def overlay(img, rec, fps, expected):
    c, cyl = rec["cmd"], rec["robot"]["cyl"]
    lines = [
        f"fps {fps:4.1f}  dlonie {rec['n_hands']}  gest {rec['gesture']}",
        f"stan {c['state']}  chwytak {'ZAMK' if c['gripper'] else 'OTW'}",
        f"v: obrot {c['v_theta_dps']:+5.1f}  wys {c['v_r_mm_s']:+5.0f}  z {c['v_z_mm_s']:+5.0f}  yaw {c['v_yaw_dps']:+5.1f}",
        f"TCP: th {cyl['theta']:+6.1f}  r {cyl['r']:5.0f}  z {cyl['z']:5.0f}  yaw {cyl['yaw']:+6.1f}",
    ]
    if expected:
        lines.append(f"ETYKIETA: {expected}")
    for i, s in enumerate(lines):
        cv2.putText(img, s, (10, 25 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
        cv2.putText(img, s, (10, 25 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
    anchor = rec.get("hand", {}).get("anchor")
    if anchor:
        h, w = img.shape[:2]
        cv2.drawMarker(img, (int(anchor[0] * w), int(anchor[1] * h)), (255, 0, 255),
                       cv2.MARKER_CROSS, 24, 2)
    if c["stop"]:
        cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), (0, 0, 255), 6)


def make_robot(args):
    if args.robot == "dry":
        return DryRunRobot()
    robot = XArmRobot(args.ip, args.allow_old_firmware, args.allow_other_model)
    robot.connect()
    info = robot.info()
    print(f"Połączono: firmware {info['version']}, SN {info['sn']}, pozycja {info['position']}")
    answer = input(SAFETY_CHECKLIST.format(ip=args.ip, home=C.HOME_POSE, speed=C.HOME_SPEED_MM_S))
    if answer.strip().upper() != "TAK":
        robot.close()
        raise SystemExit("Przerwano.")
    robot.set_gripper(False)    # znany stan startowy: chwytak otwarty
    robot.go_home()             # kończy w trybie 5 (prędkość)
    return robot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=str(C.CAMERA_INDEX))
    ap.add_argument("--model", default=C.MODEL_PATH)
    ap.add_argument("--robot", choices=("dry", "xarm"), default="dry")
    ap.add_argument("--ip", default=C.ROBOT_IP)
    ap.add_argument("--allow-old-firmware", action="store_true")
    ap.add_argument("--allow-other-model", action="store_true")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--record", default=None)
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    robot = make_robot(args)
    src = tracker = writer = None
    log = SessionLogger(note=f"[{args.robot}] {args.note}")
    expected, fps, t_prev = None, 0.0, None
    try:
        src = FrameSource(args.source)
        tracker = HandTracker(args.model)
        pipe = Pipeline(robot=robot)
        print(f"Źródło: {src.describe()}\nLog: {log.path}\nStart w stanie STOP.")
        while True:
            frame, t = src.read()
            if frame is None:
                print("Koniec obrazu.")
                break
            if C.MIRROR:
                frame = cv2.flip(frame, 1)
            if args.record:
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"),
                                             C.CAMERA_FPS, (w, h))
                writer.write(frame)

            t0 = time.monotonic()
            hands = tracker.detect(frame, t)
            rec, events = pipe.step(hands, t)
            proc_ms = (time.monotonic() - t0) * 1000
            if t_prev is not None and t > t_prev:
                inst = 1.0 / (t - t_prev)
                fps = 0.9 * fps + 0.1 * inst if fps else inst
            t_prev = t
            rec.update(fps=fps, proc_ms=proc_ms, expected=expected,
                       age_ms=(time.monotonic() - t) * 1000 if src.is_camera else None)
            log.frame(rec)
            for e in events:
                log.event(t, e)
            c, cyl = rec["cmd"], rec["robot"]["cyl"]
            log.status(t, f"fps={fps:4.1f} proc={proc_ms:4.1f}ms gest={rec['gesture']:<9} "
                          f"stan={c['state']:<5} v=({c['v_theta_dps']:+.1f}°/s {c['v_r_mm_s']:+.0f} "
                          f"{c['v_z_mm_s']:+.0f} mm/s {c['v_yaw_dps']:+.1f}°/s) "
                          f"TCP th={cyl['theta']:+.1f}° r={cyl['r']:.0f} z={cyl['z']:.0f} yaw={cyl['yaw']:+.1f}°")

            if not args.headless:
                for h in hands:
                    draw_hand(frame, h)
                overlay(frame, rec, fps, expected)
                cv2.imshow("gesture_arm (q = koniec)", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key in LABEL_KEYS or key == ord("0"):
                    expected = LABEL_KEYS.get(key)
                    log.event(t, f"ETYKIETA -> {expected}")
    except RobotError as e:
        print(f"\nBŁĄD ROBOTA: {e}")
    except KeyboardInterrupt:
        pass
    finally:
        robot.close()          # prędkość 0 + set_state(4) przy prawdziwym robocie
        log.close()
        for res in (tracker, src):
            if res is not None:
                res.close()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        print(f"Zapisano log: {log.path}\nAnaliza: python analyze_log.py {log.path}")


if __name__ == "__main__":
    main()
