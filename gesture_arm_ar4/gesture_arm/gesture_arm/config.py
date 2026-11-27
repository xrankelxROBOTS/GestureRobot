"""Wszystkie stałe w jednym miejscu.

Robot: X3D AR4 EDU (= UFACTORY Lite 6), 6 osi, sterowany przez Ethernet
biblioteką xarm-python-sdk. Wartości oznaczone [KALIBRACJA] to punkt
startowy, nie prawda — zmierzcie je na stanowisku i wpiszcie własne.
Jednostki: mm, stopnie, sekundy.
"""

# --------------------------------------------------------------------------
# ROBOT
# --------------------------------------------------------------------------
ROBOT_IP = "192.168.1.153"
MIN_FIRMWARE = (1, 8, 0)    # od tej wersji działa `duration` w trybie prędkości
LITE6_DEVICE_TYPE = 9       # SDK: Lite 6 = axis 6 i device_type 9

# Pozycja bazowa TCP: [x, y, z, roll, pitch, yaw]. roll=180, pitch=0 =
# chwytak skierowany pionowo w dół (tak ustawia go przycisk „Wyrównaj”).
HOME_POSE = [250.0, 0.0, 200.0, 180.0, 0.0, 0.0]   # [KALIBRACJA] w Studio
HOME_SPEED_MM_S = 50.0      # jazda do HOME w trybie 0 — powoli

# Prędkość w trybie 5 jest ważna najwyżej tyle sekund (watchdog w samym
# robocie). Jeśli program się zawiesi, robot stanie po tym czasie.
VELOCITY_DURATION_S = 0.3

# Przestrzeń robocza w układzie CYLINDRYCZNYM wokół osi podstawy.
# Drugą warstwą jest „Granica bezpieczeństwa” ustawiona w UFACTORY Studio.
THETA_LIMITS_DEG = (-90.0, 90.0)   # obrót wokół podstawy, 0 = oś X robota
R_LIMITS_MM = (150.0, 380.0)       # wysięg; < 150 mm = okolica osobliwości przy podstawie
Z_LIMITS_MM = (60.0, 350.0)        # [KALIBRACJA] z_min zależy od chwytaka i stołu
YAW_LIMITS_DEG = (-150.0, 150.0)   # obrót chwytaka wokół pionu
SOFT_ZONE_MM = 25.0                # przy granicy prędkość maleje liniowo do 0
SOFT_ZONE_DEG = 8.0

# --------------------------------------------------------------------------
# KAMERA
# --------------------------------------------------------------------------
CAMERA_INDEX = 0            # Logitech C270
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
CAMERA_FPS = 30
USE_MJPG = True
MIRROR = True               # obraz jak w lustrze — MUSI być True (MediaPipe
                            # zakłada odbity obraz przy lewa/prawa dłoń)

# --------------------------------------------------------------------------
# MEDIAPIPE
# --------------------------------------------------------------------------
MODEL_PATH = "models/hand_landmarker.task"
NUM_HANDS = 2               # 2 tylko po to, żeby zatrzymać robota przy dwóch dłoniach
MIN_DETECTION_CONF = 0.6
MIN_PRESENCE_CONF = 0.6
MIN_TRACKING_CONF = 0.5
OPERATOR_HAND = "any"       # "any", "Right" albo "Left"

# --------------------------------------------------------------------------
# KLASYFIKACJA GESTÓW (kąty w 3D na world landmarks)
# --------------------------------------------------------------------------
FINGER_EXTENDED_MAX_DEG = 55.0   # [KALIBRACJA]
FINGER_FOLDED_MIN_DEG = 95.0     # [KALIBRACJA]
THUMB_OUT_RATIO = 0.55
OPEN_PALM_REQUIRES_THUMB = False
V_MIN_SPREAD_DEG = 12.0

# --------------------------------------------------------------------------
# CZASY (sekundy, nie klatki)
# --------------------------------------------------------------------------
GESTURE_CONFIRM_S = 0.12    # histereza gestu
WATCHDOG_S = 0.30           # brak dłoni dłużej = STOP
TWO_HANDS_S = 0.10          # dwie dłonie dłużej = STOP
HOME_HOLD_S = 1.5           # V trzymane = HOME
GRIP_TOGGLE_HOLD_S = 0.5    # palec wskazujący trzymany = przełącz chwytak

# --------------------------------------------------------------------------
# FILTR ONE EURO
# --------------------------------------------------------------------------
EURO_MIN_CUTOFF_HZ = 1.0    # [KALIBRACJA]
EURO_BETA = 8.0             # [KALIBRACJA] dla współrzędnych 0..1
EURO_D_CUTOFF_HZ = 1.0

# --------------------------------------------------------------------------
# MAPOWANIE GESTÓW (wirtualny joystick)
# --------------------------------------------------------------------------
MOVE_GESTURE = "OPEN_PALM"   # jazda: obrót ramienia, wysokość, wysięg
TOOL_GESTURE = "PINKY"       # obrót chwytaka wokół pionu
HOLD_GESTURE = "FIST"        # sprzęgło: robot stoi, można przełożyć rękę
GRIP_TOGGLE_GESTURE = "INDEX"
HOME_GESTURE = "V"

# Wychylenie dłoni od miejsca, w którym zaczął się gest (część kadru 0..1).
# Poniżej DEAD = 0, od FULL = pełna prędkość, pomiędzy krzywa EXPO
# (EXPO > 1 = dokładniejsze sterowanie przy małych wychyleniach).
LATERAL_DEAD = 0.04
LATERAL_FULL = 0.20
DEPTH_DEAD = 0.10           # ln(rozmiar_dłoni / rozmiar_na_starcie)
DEPTH_FULL = 0.35
EXPO = 1.5

MAX_THETA_DPS = 30.0        # obrót ramienia [°/s]
MAX_R_MM_S = 80.0           # wysięg [mm/s]
MAX_Z_MM_S = 80.0           # wysokość [mm/s]
MAX_YAW_DPS = 45.0          # obrót chwytaka [°/s]
MAX_LIN_ACC = 400.0         # rampa [mm/s²]
MAX_ANG_ACC = 150.0         # rampa [°/s²]

THETA_DIRECTION = +1        # [KALIBRACJA] znaki zależą od ustawienia
Z_DIRECTION = +1            #   kamery względem robota
R_DIRECTION = +1            #   (+1: dłoń bliżej kamery = chwytak dalej od podstawy)
YAW_DIRECTION = +1
YAW_FOLLOWS_BASE = True     # chwytak obraca się razem z ramieniem (jak przy obrocie J1)

# --------------------------------------------------------------------------
# LOGI
# --------------------------------------------------------------------------
LOG_DIR = "logs"
CONSOLE_STATUS_EVERY_S = 1.0
