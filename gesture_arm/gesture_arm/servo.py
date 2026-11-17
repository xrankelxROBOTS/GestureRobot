"""Warstwa serw: limity kątów -> ograniczenie prędkości (rampa) -> impuls PWM.

Teraz działa "na sucho" (DryRunBus): liczy i loguje dokładnie to, co
w etapie 4 pójdzie do PCA9685. W etapie 4 podmieniacie TYLKO szynę
(bus) na Pca9685Bus — reszta kodu się nie zmienia.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import config as C
from .command import ArmCommand


@dataclass
class Joint:
    name: str
    channel: int
    min_deg: float
    max_deg: float
    home_deg: float
    max_speed_dps: float
    offset_deg: float = 90.0     # kąt serwa, gdy kąt stawu = 0
    invert: bool = False
    pulse_min_us: float = C.SERVO_PULSE_MIN_US
    pulse_max_us: float = C.SERVO_PULSE_MAX_US
    servo_range_deg: float = C.SERVO_RANGE_DEG

    def clamp(self, deg: float) -> float:
        return max(self.min_deg, min(self.max_deg, deg))

    def servo_deg(self, joint_deg: float) -> float:
        return self.offset_deg + (-joint_deg if self.invert else joint_deg)

    def pulse_us(self, joint_deg: float) -> float:
        s = max(0.0, min(self.servo_range_deg, self.servo_deg(joint_deg)))
        return self.pulse_min_us + s / self.servo_range_deg * (self.pulse_max_us - self.pulse_min_us)


def us_to_ticks(us: float, freq_hz: float = C.PCA9685_FREQ_HZ) -> int:
    """PCA9685 ma 12 bitów = 4096 kroków na okres (20 ms przy 50 Hz)."""
    return int(round(us * freq_hz * 4096 / 1_000_000))


class DryRunBus:
    """Zamiast wysyłać do sprzętu — zapamiętuje ostatni impuls na kanale."""
    def __init__(self):
        self.last: dict[int, tuple[float, int]] = {}

    def set_pulse_us(self, channel: int, us: float) -> None:
        self.last[channel] = (us, us_to_ticks(us))


class Pca9685Bus:  # pragma: no cover — etap 4, osoba 2
    """Szkielet na etap 4. Np. z biblioteką adafruit-circuitpython-pca9685:
        pca = PCA9685(busio.I2C(board.SCL, board.SDA)); pca.frequency = 50
        pca.channels[ch].duty_cycle = int(us / 20000 * 0xFFFF)
    albo z przykładów Waveshare dla HAT-a. Najpierw sprawdźcie adres I2C
    poleceniem:  i2cdetect -y 1   (PCA9685 domyślnie 0x40).
    """
    def set_pulse_us(self, channel: int, us: float) -> None:
        raise NotImplementedError("Etap 4: podłączenie PCA9685")


def default_joints() -> dict[str, Joint]:
    return {name: Joint(name=name, **params) for name, params in C.JOINTS.items()}


class ArmServos:
    def __init__(self, bus=None, joints: dict[str, Joint] | None = None):
        self.bus = bus or DryRunBus()
        self.joints = joints or default_joints()
        # start: zakładamy pozycję bazową (realne serwo nie mówi, gdzie jest!)
        self.current = {n: j.home_deg for n, j in self.joints.items()}
        self.target = dict(self.current)

    def gripper_deg(self, g: float) -> float:
        return C.GRIPPER_OPEN_DEG + g * (C.GRIPPER_CLOSED_DEG - C.GRIPPER_OPEN_DEG)

    def update(self, cmd: ArmCommand, dt: float) -> dict:
        dt = max(0.0, min(dt, C.SERVO_LOOP_MAX_DT_S))
        wanted = {
            "base": cmd.base_deg,
            "shoulder": self.joints["shoulder"].home_deg,   # etap 4: z IK
            "elbow": self.joints["elbow"].home_deg,         # etap 4: z IK
            "gripper": self.gripper_deg(cmd.gripper),
        }
        out = {}
        for name, j in self.joints.items():
            tgt = j.clamp(wanted[name])
            if cmd.stop and name != "gripper":
                tgt = self.current[name]          # zamroź ramię w miejscu
            self.target[name] = tgt
            step = j.max_speed_dps * dt
            delta = max(-step, min(step, tgt - self.current[name]))
            self.current[name] = j.clamp(self.current[name] + delta)
            us = j.pulse_us(self.current[name])
            self.bus.set_pulse_us(j.channel, us)
            out[name] = {"target": round(tgt, 2), "actual": round(self.current[name], 2),
                         "pulse_us": round(us, 1), "ticks": us_to_ticks(us)}
        return out
