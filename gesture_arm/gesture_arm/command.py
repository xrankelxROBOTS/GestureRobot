"""WSPÓLNY FORMAT KOMENDY — kontrakt między osobą 1 (wizja) a osobą 2
(kinematyka i serwa). Zmieniacie go tylko razem i tylko świadomie.

Współrzędne CYLINDRYCZNE, nie x/y/z: ramię ma obrót podstawy + dwa ogniwa
(bark, łokieć) pracujące w jednej pionowej płaszczyźnie, więc kinematyka
odwrotna i tak liczy się w (r, z), a podstawa osobno. Gdyby ktoś potrzebował
x, y:  x = r·cos(base), y = r·sin(base).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class ArmCommand:
    t: float                    # czas [s] (time.monotonic lub czas wideo)
    seq: int                    # numer kolejny komendy
    mode: str = "TELEOP"        # TELEOP / PLAYBACK / ASSIST (etapy 5-6)
    state: str = "STOP"         # STOP / IDLE / ROTATE (+ MOVE w etapie 4)
    stop: bool = True           # True = zamroź ruch ramienia TU, GDZIE JEST
    home: bool = False          # True = jedź do pozycji bazowej (raz)
    base_deg: float = 0.0       # cel obrotu podstawy, 0 = przód
    r_mm: float | None = None   # cel: odległość chwytaka od osi (etap 4)
    z_mm: float | None = None   # cel: wysokość chwytaka (etap 4)
    gripper: float = 0.0        # 0.0 = otwarty, 1.0 = zamknięty

    def to_dict(self) -> dict:
        return asdict(self)
