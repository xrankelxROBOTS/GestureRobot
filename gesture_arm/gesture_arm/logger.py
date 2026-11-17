"""Logi: plik JSONL (1 linia = 1 klatka, do analizy) + czytelna konsola."""
from __future__ import annotations

import json
import os
from datetime import datetime

from . import config as C


def _round(o, nd=4):
    if isinstance(o, float):
        return round(o, nd)
    if isinstance(o, dict):
        return {k: _round(v, nd) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_round(v, nd) for v in o]
    return o


def config_snapshot() -> dict:
    return {k: getattr(C, k) for k in dir(C) if k.isupper()}


class SessionLogger:
    def __init__(self, log_dir: str = C.LOG_DIR, note: str = ""):
        os.makedirs(log_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = os.path.join(log_dir, f"session_{stamp}.jsonl")
        self._f = open(self.path, "w", encoding="utf-8")
        # pierwsza linia: z jakimi parametrami był ten pomiar
        self.write({"type": "header", "started": stamp, "note": note,
                    "config": config_snapshot()})
        self._t0: float | None = None
        self._last_status = -1e9

    def write(self, rec: dict) -> None:
        self._f.write(json.dumps(_round(rec), ensure_ascii=False) + "\n")

    def frame(self, rec: dict) -> None:
        rec["type"] = "frame"
        self.write(rec)

    def rel(self, t: float) -> float:
        if self._t0 is None:
            self._t0 = t
        return t - self._t0

    def event(self, t: float, msg: str) -> None:
        print(f"[{self.rel(t):8.3f}s] {msg}", flush=True)

    def status(self, t: float, line: str) -> None:
        if t - self._last_status >= C.CONSOLE_STATUS_EVERY_S:
            self._last_status = t
            print(f"[{self.rel(t):8.3f}s]   {line}", flush=True)

    def close(self) -> None:
        self._f.close()
