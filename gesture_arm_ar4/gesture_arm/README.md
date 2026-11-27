# gesture_arm — sterowanie robotem AR4 EDU gestami z kamery

Kamera -> MediaPipe -> gest -> wirtualny joystick -> prędkość chwytaka
-> AR4 EDU (= UFACTORY Lite 6) przez Ethernet, tryb 5 (prędkość).
Bez robota wszystko działa na symulacji (`--robot dry`, domyślnie).
Pełne wyjaśnienie: dokument z planem działania.

## Instalacja (laptop albo Raspberry Pi 5 z 64-bitowym Raspberry Pi OS)

    python -m venv .venv
    source .venv/bin/activate            # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

Model MediaPipe (jednorazowo) do `models/hand_landmarker.task`:

    https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task

## Połączenie z robotem (Raspberry Pi, kabel Ethernet prosto do robota)

    sudo nmcli con add type ethernet ifname eth0 con-name robot ipv4.method manual ipv4.addresses 192.168.1.50/24
    sudo nmcli con up robot
    ping 192.168.1.153
    python check_robot.py               # tylko odczyt: firmware, model, błędy, pozycja

UFACTORY Studio: http://192.168.1.153:18333

## Uruchomienie — w tej kolejności

    python -m pytest -q tests           # musi być 36 passed
    python main.py                      # kamera + SYMULACJA robota
    python main.py --source r1.mp4      # test na nagraniu
    python first_motion.py              # pierwszy ruch robota bez gestów (krok po kroku)
    python main.py --robot xarm         # gesty -> prawdziwy robot
    python analyze_log.py logs/session_....jsonl

## Gesty

| gest | działanie |
|---|---|
| otwarta dłoń + ruch | lewo/prawo = obrót ramienia, góra/dół = wysokość, bliżej/dalej od kamery = wysięg |
| mały palec + ruch lewo/prawo | obrót chwytaka |
| pięść | robot stoi (sprzęgło) — można przełożyć rękę |
| palec wskazujący 0,5 s | chwytak: otwórz <-> zamknij |
| V 1,5 s | powrót do HOME |
| brak dłoni > 0,3 s albo dwie dłonie | STOP |

Prędkość zależy od tego, jak daleko dłoń odjechała od miejsca, w którym
zaczęliście gest (fioletowy krzyżyk na podglądzie).

## Pliki

| plik | co robi |
|---|---|
| `gesture_arm/config.py` | wszystkie parametry: IP, HOME, przestrzeń robocza, prędkości, progi |
| `gesture_arm/vision.py` | kamera w wątku, MediaPipe Hand Landmarker |
| `gesture_arm/features.py` | zgięcia palców, środek i rozmiar dłoni |
| `gesture_arm/gestures.py` | klasyfikacja gestu + histereza |
| `gesture_arm/filters.py` | filtr One Euro |
| `gesture_arm/controller.py` | stany STOP/IDLE/HOLD/MOVE/TOOL, joystick, rampa, chwytak, HOME |
| `gesture_arm/command.py` | **wspólny format komendy** |
| `gesture_arm/kinematics.py` | granice przestrzeni, zamiana prędkości cylindrycznych na X/Y |
| `gesture_arm/robot.py` | `DryRunRobot` (symulacja) i `XArmRobot` (AR4 EDU) |
| `gesture_arm/pipeline.py` | jedna klatka przez cały łańcuch |
| `main.py`, `check_robot.py`, `first_motion.py`, `analyze_log.py` | programy |
