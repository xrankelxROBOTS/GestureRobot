# gesture_arm — etap 3: wykrywanie gestów + komendy "na sucho"

Kamera -> MediaPipe -> gest -> komenda dla ramienia -> przeliczenie na impulsy
serw (bez sprzętu) -> logi. Pełne wyjaśnienie: dokument z planem działania.

## Instalacja (laptop: Python 3.11-3.13; Pi 5: Raspberry Pi OS 64-bit)

    python -m venv .venv
    source .venv/bin/activate            # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

Model (jednorazowo, ~8 MB) do `models/hand_landmarker.task`:

    https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task

## Uruchomienie

    python -m pytest -q tests           # najpierw testy: musi być 31 passed
    python main.py                      # kamera 0 + okno podglądu
    python main.py --record r1.mp4      # + nagranie do testów offline
    python main.py --source r1.mp4      # ten sam test na nagraniu
    python main.py --headless           # Pi przez SSH, bez okna
    python analyze_log.py logs/session_....jsonl

Klawisze: `q` koniec, `1..5` etykieta pokazywanego gestu
(1 OPEN_PALM, 2 FIST, 3 INDEX, 4 PINKY, 5 V), `0` koniec etykiety.

## Pliki

| plik | co robi |
|---|---|
| `gesture_arm/config.py` | wszystkie progi i parametry (tu stroicie) |
| `gesture_arm/vision.py` | kamera w wątku, MediaPipe Hand Landmarker |
| `gesture_arm/features.py` | zgięcia palców, środek dłoni, orientacja |
| `gesture_arm/gestures.py` | klasyfikacja gestu + histereza czasowa |
| `gesture_arm/filters.py` | filtr One Euro |
| `gesture_arm/controller.py` | maszyna stanów STOP/IDLE/ROTATE, watchdog, chwytak, home |
| `gesture_arm/command.py` | **wspólny format komendy** (osoba 1 <-> osoba 2) |
| `gesture_arm/servo.py` | limity, rampa, kąt -> µs -> ticki PCA9685 (dry-run) |
| `gesture_arm/pipeline.py` | jedna klatka przez cały łańcuch |
| `gesture_arm/logger.py` | log JSONL + konsola |
| `main.py`, `analyze_log.py` | program i analiza pomiarów |
