"""Filtr One Euro (Casiez, Roussel, Vogel, CHI 2012).

Dolnoprzepustowy filtr z ADAPTACYJNĄ częstotliwością odcięcia:
  * dłoń stoi    -> mocne wygładzanie (znikają drgania),
  * dłoń szybko jedzie -> słabe wygładzanie (znika opóźnienie).

Strojenie (procedura autorów):
  1. beta = 0, trzymajcie dłoń nieruchomo i zmniejszajcie min_cutoff,
     aż drgania znikną;
  2. ruszajcie dłonią szybko i zwiększajcie beta, aż opóźnienie
     przestanie przeszkadzać.
"""
from __future__ import annotations

import math


def _alpha(cutoff_hz: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self) -> None:
        self._x: float | None = None
        self._dx = 0.0
        self._t: float | None = None

    def __call__(self, x: float, t: float) -> float:
        if self._x is None or self._t is None:
            self._x, self._t = x, t
            return x
        dt = t - self._t
        if dt <= 0:
            return self._x
        dx = (x - self._x) / dt
        self._dx += _alpha(self.d_cutoff, dt) * (dx - self._dx)
        cutoff = self.min_cutoff + self.beta * abs(self._dx)
        self._x += _alpha(cutoff, dt) * (x - self._x)
        self._t = t
        return self._x
