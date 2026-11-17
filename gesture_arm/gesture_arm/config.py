"""Wszystkie stałe w jednym miejscu.

Zasada: w kodzie NIE MA "magicznych liczb". Każdy próg, który będziecie
stroić na żywo, jest tutaj, z opisem jednostki. Wartości oznaczone
[KALIBRACJA] są punktem startowym, nie prawdą — zmierzcie je na swoim
sprzęcie i wpiszcie własne.
"""

# --------------------------------------------------------------------------
# KAMERA
# --------------------------------------------------------------------------
CAMERA_INDEX = 0            # 0 = pierwsza kamera USB (Logitech C270)
FRAME_WIDTH = 640           # C270: 640x480 przy 30 fps to najlepszy kompromis
FRAME_HEIGHT = 480
CAMERA_FPS = 30
USE_MJPG = True             # MJPG zamiast YUYV -> pełne 30 fps po USB
MIRROR = True               # obraz jak w lustrze (selfie). MUSI być True:
                            # MediaPipe zakłada odbity obraz przy rozpoznaniu
                            # lewa/prawa dłoń.

# --------------------------------------------------------------------------
# MEDIAPIPE
# --------------------------------------------------------------------------
MODEL_PATH = "models/hand_landmarker.task"
NUM_HANDS = 2               # wykrywamy do 2 dłoni TYLKO po to, żeby móc
                            # zatrzymać robota, gdy w kadrze są dwie
MIN_DETECTION_CONF = 0.6
MIN_PRESENCE_CONF = 0.6
MIN_TRACKING_CONF = 0.5
OPERATOR_HAND = "any"       # "any", "Right" albo "Left"

# --------------------------------------------------------------------------
# KLASYFIKACJA GESTÓW (kąty w stopniach, liczone w 3D na world landmarks)
# --------------------------------------------------------------------------
# Zgięcie palca = kąt w stawie PIP + kąt w stawie DIP.
# Palec prosty ~0-30°, zaciśnięty w pięść ~120-180°.
FINGER_EXTENDED_MAX_DEG = 55.0   # [KALIBRACJA] poniżej = palec wyprostowany
FINGER_FOLDED_MIN_DEG = 95.0     # [KALIBRACJA] powyżej = palec zgięty
# pomiędzy = "częściowo" -> gest UNKNOWN (celowo: lepiej nic nie robić
# niż zgadywać)

THUMB_OUT_RATIO = 0.55      # [KALIBRACJA] odl(kciuk_czubek, MCP wskazującego)
                            # / rozmiar dłoni; powyżej = kciuk odchylony
OPEN_PALM_REQUIRES_THUMB = False
V_MIN_SPREAD_DEG = 12.0     # minimalny kąt między wskazującym a środkowym
                            # w geście V (odróżnia V od "dwóch palców razem")

# --------------------------------------------------------------------------
# HISTEREZA CZASOWA (debounce) — w SEKUNDACH, nie w klatkach,
# bo laptop i Pi mają różne fps
# --------------------------------------------------------------------------
GESTURE_CONFIRM_S = 0.12    # gest musi trwać tyle, żeby został przyjęty
WATCHDOG_S = 0.30           # brak dłoni dłużej niż tyle = STOP (z założeń)
TWO_HANDS_S = 0.10          # dwie dłonie dłużej niż tyle = STOP
HOME_HOLD_S = 1.5           # gest V trzymany tyle = powrót do bazy

# --------------------------------------------------------------------------
# FILTR ONE EURO (wygładzanie pozycji dłoni, współrzędne 0..1)
# --------------------------------------------------------------------------
EURO_MIN_CUTOFF_HZ = 1.0    # [KALIBRACJA] mniejsze = mniej drgań w spoczynku
EURO_BETA = 8.0             # [KALIBRACJA] większe = mniejsze opóźnienie
                            # przy szybkim ruchu
EURO_D_CUTOFF_HZ = 1.0

# --------------------------------------------------------------------------
# MAPOWANIE GESTÓW NA DZIAŁANIA
# --------------------------------------------------------------------------
# Gesty, przy których poziomy ruch dłoni obraca podstawę.
# Wersja z zadania: tylko otwarta dłoń. Jeśli chcecie przenosić klocek
# z obrotem (pięść + ruch), dopiszcie "FIST" — patrz plan, rozdział 2.
ROTATE_GESTURES = ("OPEN_PALM",)
GRIP_CLOSE_GESTURES = ("FIST",)
GRIP_OPEN_GESTURES = ("OPEN_PALM",)
HOME_GESTURE = "V"

# Obrót podstawy: ile stopni na całą szerokość kadru (x od 0 do 1).
# 300°/kadr => przesunięcie dłoni o ~60% kadru = cały zakres 180°.
BASE_GAIN_DEG_PER_FRAME = 300.0   # [KALIBRACJA]
BASE_DIRECTION = +1               # [KALIBRACJA] -1 jeśli robot kręci się
                                  # w przeciwną stronę niż dłoń

# --------------------------------------------------------------------------
# SERWA — tryb "na sucho" (dry-run) teraz, PCA9685 w etapie 4.
# Kąty stawów: 0° = pozycja środkowa. Wszystko [KALIBRACJA] na waszym
# egzemplarzu ramienia Waveshare — kanały też sprawdźcie z dokumentacją HAT.
# --------------------------------------------------------------------------
PCA9685_FREQ_HZ = 50
SERVO_LOOP_MAX_DT_S = 0.1   # większa przerwa między klatkami nie da skoku

JOINTS = {
    #  nazwa       kanał  min°   max°   home°  max°/s  offset° invert
    "base":     dict(channel=0, min_deg=-80, max_deg=80, home_deg=0,
                     max_speed_dps=90, offset_deg=90, invert=False),
    "shoulder": dict(channel=1, min_deg=-45, max_deg=60, home_deg=0,
                     max_speed_dps=60, offset_deg=90, invert=False),
    "elbow":    dict(channel=2, min_deg=-60, max_deg=60, home_deg=0,
                     max_speed_dps=60, offset_deg=90, invert=False),
    "gripper":  dict(channel=3, min_deg=-30, max_deg=40, home_deg=-30,
                     max_speed_dps=120, offset_deg=90, invert=False),
}
GRIPPER_OPEN_DEG = -30      # [KALIBRACJA] kąt stawu chwytaka: otwarty
GRIPPER_CLOSED_DEG = 35     # [KALIBRACJA] zamknięty (NIE do oporu — serwo
                            # wciśnięte w klocek grzeje się i pali)
SERVO_PULSE_MIN_US = 500    # [KALIBRACJA] impuls dla 0° serwa
SERVO_PULSE_MAX_US = 2500   # [KALIBRACJA] impuls dla 180° serwa
SERVO_RANGE_DEG = 180

# --------------------------------------------------------------------------
# LOGI
# --------------------------------------------------------------------------
LOG_DIR = "logs"
CONSOLE_STATUS_EVERY_S = 1.0   # linia statusu w konsoli co tyle sekund
