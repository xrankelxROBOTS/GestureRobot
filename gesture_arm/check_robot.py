"""Diagnostyka robota — TYLKO ODCZYT, robot się nie rusza.

    python check_robot.py               # 192.168.1.153 z config.py
    python check_robot.py 192.168.1.111 # inny adres (np. po resecie IP)

Wypisuje firmware, model, stan, błędy i pozycję oraz sprawdza, czy
firmware obsługuje automatyczne zatrzymanie prędkości (duration, >= 1.8.0).
"""
import sys

from gesture_arm import config as C


def main():
    ip = sys.argv[1] if len(sys.argv) > 1 else C.ROBOT_IP
    try:
        from xarm.wrapper import XArmAPI
    except ImportError:
        sys.exit("Brak biblioteki: pip install xarm-python-sdk")

    arm = XArmAPI(ip, is_radian=False)
    if not arm.connected:
        sys.exit(f"Brak połączenia z {ip}. Sprawdź: kabel, IP Raspberry (192.168.1.x), ping {ip}.")
    try:
        _, version = arm.get_version()
        code_p, pos = arm.get_position()
        code_a, ang = arm.get_servo_angle()
        is_lite6 = arm.axis == 6 and arm.device_type == C.LITE6_DEVICE_TYPE
        fw_ok = tuple(arm.version_number) >= C.MIN_FIRMWARE
        print(f"Adres:            {ip}")
        print(f"Firmware:         {version}  (numer {arm.version_number})")
        print(f"Numer seryjny:    {arm.sn}")
        print(f"Osie / typ:       {arm.axis} / {arm.device_type}  -> "
              f"{'Lite 6 (AR4 EDU)' if is_lite6 else 'INNY MODEL — sprawdź!'}")
        print(f"Tryb / stan:      {arm.mode} / {arm.state}  (stan 4 = zatrzymany, normalne po starcie)")
        print(f"Błąd / ostrz.:    C{arm.error_code} / {arm.warn_code}  (0 = brak)")
        print(f"Pozycja TCP:      {pos if code_p == 0 else 'błąd ' + str(code_p)}")
        print(f"Kąty przegubów:   {ang if code_a == 0 else 'błąd ' + str(code_a)}")
        print()
        print(f"Zabezpieczenie 'duration' (firmware >= {'.'.join(map(str, C.MIN_FIRMWARE))}): "
              f"{'TAK' if fw_ok else 'NIE — zaktualizuj firmware przed sterowaniem gestami'}")
    finally:
        arm.disconnect()


if __name__ == "__main__":
    main()
