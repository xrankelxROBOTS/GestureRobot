"""WSPÓLNY FORMAT KOMENDY — kontrakt między wizją (osoba 1) a warstwą
robota (osoba 2). Zmieniacie go tylko razem i tylko świadomie.

Komenda to PRĘDKOŚCI w układzie CYLINDRYCZNYM wokół osi podstawy:
  theta — obrót całego ramienia wokół pionu [°/s]
  r     — wysięg, odległość chwytaka od osi podstawy [mm/s]
  z     — wysokość [mm/s]
  yaw   — obrót chwytaka wokół pionu [°/s]
Chwytak jest zawsze skierowany w dół (roll = 180°, pitch = 0°, stałe).
Zamiana na prędkości X/Y robota: kinematics.cylindrical_to_cartesian().
"""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class ArmCommand:
    t: float                    # czas [s]
    seq: int                    # numer kolejny komendy
    mode: str = "TELEOP"        # TELEOP / PLAYBACK / ASSIST (etapy 5-6)
    state: str = "STOP"         # STOP / IDLE / HOLD / MOVE / TOOL
    stop: bool = True           # True = prędkość 0 (z rampą)
    home: bool = False          # True = jednorazowo: jedź do HOME_POSE
    v_theta_dps: float = 0.0
    v_r_mm_s: float = 0.0
    v_z_mm_s: float = 0.0
    v_yaw_dps: float = 0.0
    gripper: int = 0            # 0 = otwarty, 1 = zamknięty
    gripper_changed: bool = False   # True tylko w klatce, w której zmieniono

    def to_dict(self) -> dict:
        return asdict(self)
