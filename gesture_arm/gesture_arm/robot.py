"""Warstwa robota. Dwie implementacje o tym samym interfejsie:

  DryRunRobot — symulacja (całkuje prędkość w czasie). Do pracy bez
                robota, testów i odtwarzania nagrań.
  XArmRobot   — prawdziwy AR4 EDU (= UFACTORY Lite 6) przez xarm-python-sdk,
                tryb 5 (sterowanie prędkością kartezjańską).

Interfejs: connect(), info(), update(t), get_pose(), send_velocity(v6, t),
set_gripper(closed), go_home(), stop(), close().
"""
from __future__ import annotations

import time

from . import config as C


class RobotError(RuntimeError):
    pass


class DryRunRobot:
    def __init__(self, pose=None, duration_s: float = C.VELOCITY_DURATION_S):
        self.pose = list(pose or C.HOME_POSE)
        self.duration_s = duration_s
        self.v = [0.0] * 6
        self.gripper_closed = False
        self._v_t: float | None = None
        self._t: float | None = None
        self.home_count = 0

    def connect(self) -> None:
        pass

    def info(self) -> dict:
        return {"model": "dry-run", "pose": list(self.pose)}

    def update(self, t: float) -> None:
        """Całkowanie ruchu od poprzedniego wywołania. Jak w robocie:
        prędkość wygasa po duration_s bez nowej komendy."""
        if self._t is not None and t > self._t:
            dt = t - self._t
            if self._v_t is not None and t - self._v_t > self.duration_s:
                self.v = [0.0] * 6
            for i in range(6):
                self.pose[i] += self.v[i] * dt
        self._t = t

    def get_pose(self) -> list[float]:
        return list(self.pose)

    def send_velocity(self, v6, t: float) -> None:
        self.v, self._v_t = list(v6), t

    def set_gripper(self, closed: bool) -> None:
        self.gripper_closed = closed

    def go_home(self) -> None:
        self.v = [0.0] * 6
        self.pose = list(C.HOME_POSE)
        self.home_count += 1

    def stop(self) -> None:
        self.v = [0.0] * 6

    def close(self) -> None:
        self.stop()


class XArmRobot:  # pragma: no cover — wymaga prawdziwego robota
    def __init__(self, ip: str = C.ROBOT_IP, allow_old_firmware: bool = False,
                 allow_other_model: bool = False):
        self.ip = ip
        self.allow_old_firmware = allow_old_firmware
        self.allow_other_model = allow_other_model
        self.arm = None
        self.duration = C.VELOCITY_DURATION_S

    # --- połączenie i kontrola zgodności -------------------------------
    def connect(self) -> None:
        from xarm.wrapper import XArmAPI   # pip install xarm-python-sdk
        self.arm = XArmAPI(self.ip, is_radian=False)
        if not self.arm.connected:
            raise RobotError(f"Brak połączenia z {self.ip}. Sprawdź kabel, IP Pi i ping.")
        info = self.info()
        if not (info["axis"] == 6 and info["device_type"] == C.LITE6_DEVICE_TYPE):
            msg = f"To nie wygląda na Lite 6/AR4 EDU: axis={info['axis']} device_type={info['device_type']}"
            if not self.allow_other_model:
                raise RobotError(msg + " (użyj --allow-other-model, jeśli wiesz, co robisz)")
            print("UWAGA:", msg)
        if tuple(info["version_number"]) < C.MIN_FIRMWARE:
            msg = (f"Firmware {info['version']} < {'.'.join(map(str, C.MIN_FIRMWARE))}: "
                   "robot NIE zatrzyma się sam, jeśli program się zawiesi.")
            if not self.allow_old_firmware:
                raise RobotError(msg + " Zaktualizuj firmware w UFACTORY Studio.")
            print("UWAGA:", msg)
            self.duration = -1
        if info["error_code"]:
            print(f"Robot zgłasza błąd C{info['error_code']} — czyszczę.")
        self.arm.clean_warn()
        self.arm.clean_error()
        self.arm.motion_enable(True)
        self.arm.set_mode(0)
        self.arm.set_state(0)
        time.sleep(0.5)

    def info(self) -> dict:
        a = self.arm
        _, version = a.get_version()
        code, pos = a.get_position()
        return {"ip": self.ip, "version": version, "version_number": a.version_number,
                "axis": a.axis, "device_type": a.device_type, "sn": a.sn,
                "state": a.state, "mode": a.mode, "error_code": a.error_code,
                "warn_code": a.warn_code, "position": pos if code == 0 else None}

    def _check(self, code: int, what: str) -> None:
        if code != 0:
            raise RobotError(f"{what}: kod {code}, błąd robota C{self.arm.error_code}, "
                             f"ostrzeżenie {self.arm.warn_code}")

    def start_velocity_mode(self) -> None:
        self._check(self.arm.set_mode(5), "set_mode(5)")
        self._check(self.arm.set_state(0), "set_state(0)")
        time.sleep(0.3)

    # --- pętla sterowania ---------------------------------------------
    def update(self, t: float) -> None:
        if self.arm.error_code:
            raise RobotError(f"Robot zgłosił błąd C{self.arm.error_code} — patrz Dodatek 1 instrukcji")

    def get_pose(self) -> list[float]:
        code, pos = self.arm.get_position()
        self._check(code, "get_position")
        return list(pos)

    def send_velocity(self, v6, t: float) -> None:
        self._check(self.arm.vc_set_cartesian_velocity(list(v6), duration=self.duration),
                    "vc_set_cartesian_velocity")

    def set_gripper(self, closed: bool) -> None:
        code = self.arm.close_lite6_gripper() if closed else self.arm.open_lite6_gripper()
        self._check(code, "chwytak")

    def go_home(self) -> None:
        self.stop()
        self._check(self.arm.set_mode(0), "set_mode(0)")
        self._check(self.arm.set_state(0), "set_state(0)")
        time.sleep(0.2)
        x, y, z, roll, pitch, yaw = C.HOME_POSE
        self._check(self.arm.set_position(x=x, y=y, z=z, roll=roll, pitch=pitch, yaw=yaw,
                                          speed=C.HOME_SPEED_MM_S, wait=True, timeout=30),
                    "jazda do HOME")
        self.start_velocity_mode()

    def stop(self) -> None:
        if self.arm is not None and self.arm.mode == 5:
            self.arm.vc_set_cartesian_velocity([0.0] * 6, duration=self.duration)

    def close(self) -> None:
        if self.arm is None:
            return
        try:
            self.stop()
            self.arm.set_state(4)        # zatrzymanie i wyczyszczenie bufora komend
        finally:
            self.arm.disconnect()
