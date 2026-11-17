"""Etap 3: kamera -> gesty -> komendy -> serwa NA SUCHO. Wszystko do logów.

Uruchomienie:
    python main.py                      # kamera 0, z podglądem
    python main.py --source 1           # inna kamera
    python main.py --source nagranie.mp4  # test offline na nagraniu
    python main.py --headless           # bez okna (Raspberry Pi przez SSH)
    python main.py --record test.mp4    # dodatkowo nagraj surowy obraz

Klawisze w oknie podglądu:
    q / Esc  — koniec
    1..5     — "teraz pokazuję": 1 OPEN_PALM, 2 FIST, 3 INDEX, 4 PINKY, 5 V
    0        — koniec etykiety (do pomiaru skuteczności, patrz analyze_log.py)
"""
from __future__ import annotations

import argparse
import time

import cv2

from gesture_arm import config as C
from gesture_arm.logger import SessionLogger
from gesture_arm.pipeline import Pipeline
from gesture_arm.vision import FrameSource, HandTracker, draw_hand

LABEL_KEYS = {ord("1"): "OPEN_PALM", ord("2"): "FIST", ord("3"): "INDEX",
              ord("4"): "PINKY", ord("5"): "V"}


def overlay(img, rec, fps, expected):
    lines = [
        f"fps {fps:4.1f}  dlonie {rec['n_hands']}",
        f"raw {rec['raw']:<9} gest {rec['gesture']}",
        f"stan {rec['cmd']['state']}  chwytak {'ZAMK' if rec['cmd']['gripper'] else 'OTW'}",
        f"baza cel {rec['servo']['base']['target']:+6.1f}  akt {rec['servo']['base']['actual']:+6.1f}",
    ]
    if expected:
        lines.append(f"ETYKIETA: {expected}")
    for i, s in enumerate(lines):
        cv2.putText(img, s, (10, 25 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(img, s, (10, 25 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
    if rec["cmd"]["stop"]:
        cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), (0, 0, 255), 6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=str(C.CAMERA_INDEX))
    ap.add_argument("--model", default=C.MODEL_PATH)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--record", default=None, help="nagraj surowy obraz do pliku .mp4")
    ap.add_argument("--note", default="", help="opis sesji zapisany w logu")
    args = ap.parse_args()

    src = FrameSource(args.source)
    tracker = HandTracker(args.model)
    log = SessionLogger(note=args.note)
    pipe = Pipeline()
    writer = None
    expected = None
    frame_idx, fps, t_prev = 0, 0.0, None
    print(f"Źródło: {src.describe()}\nLog: {log.path}\nStart w stanie STOP.")

    try:
        while True:
            frame, t = src.read()
            if frame is None:
                print("Koniec obrazu.")
                break
            if C.MIRROR:
                frame = cv2.flip(frame, 1)
            if args.record and writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"),
                                         C.CAMERA_FPS, (w, h))
            if writer is not None:
                writer.write(frame)

            t_proc0 = time.monotonic()
            hands = tracker.detect(frame, t)
            rec, events = pipe.step(hands, t)
            proc_ms = (time.monotonic() - t_proc0) * 1000

            if t_prev is not None and t > t_prev:
                fps = 0.9 * fps + 0.1 * (1.0 / (t - t_prev)) if fps else 1.0 / (t - t_prev)
            t_prev = t
            frame_idx += 1

            rec.update(frame=frame_idx, fps=fps, proc_ms=proc_ms,
                       age_ms=(time.monotonic() - t) * 1000 if src.is_camera else None,
                       expected=expected)
            log.frame(rec)
            for e in events:
                log.event(t, e)
            b = rec["servo"]["base"]
            log.status(t, f"fps={fps:4.1f} proc={proc_ms:4.1f}ms gest={rec['gesture']:<9} "
                          f"stan={rec['cmd']['state']:<6} baza cel={b['target']:+6.1f}° "
                          f"akt={b['actual']:+6.1f}° ({b['pulse_us']:.0f}us/{b['ticks']}) "
                          f"chwytak={rec['cmd']['gripper']:.0f}")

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
    except KeyboardInterrupt:
        pass
    finally:
        log.close()
        tracker.close()
        src.close()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        print(f"Zapisano log: {log.path}\nAnaliza: python analyze_log.py {log.path}")


if __name__ == "__main__":
    main()
