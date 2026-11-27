"""Analiza logu sesji: wydajność, stabilność gestów, skuteczność.

    python analyze_log.py logs/session_XXXX.jsonl
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict

import numpy as np

SETTLE_S = 0.5   # po zmianie etykiety ignorujemy tyle sekund (czas na zmianę dłoni)


def load(path):
    header, frames = None, []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("type") == "header":
                header = r
            elif r.get("type") == "frame":
                frames.append(r)
    return header, frames


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else float("nan")


def main(path):
    header, fr = load(path)
    if not fr:
        print("Pusty log.")
        return
    t = np.array([r["t"] for r in fr])
    dur = t[-1] - t[0]
    dt = np.diff(t)
    print(f"Plik: {path}\nNotatka: {header.get('note') if header else ''}")
    print(f"Czas: {dur:.1f} s, klatek: {len(fr)}")
    if len(dt):
        print(f"FPS: średnio {1 / dt.mean():.1f}, najgorsze 5% klatek: {1 / pct(dt, 95):.1f}")
    proc = [r["proc_ms"] for r in fr if r.get("proc_ms") is not None]
    age = [r["age_ms"] for r in fr if r.get("age_ms") is not None]
    if proc:
        print(f"Przetwarzanie klatki: średnio {np.mean(proc):.1f} ms, p95 {pct(proc, 95):.1f} ms")
    if age:
        print(f"Opóźnienie odczyt->komenda: średnio {np.mean(age):.1f} ms, p95 {pct(age, 95):.1f} ms")

    # czas w każdym geście (stabilnym)
    share = Counter()
    for r, d in zip(fr[:-1], dt):
        share[r["gesture"]] += d
    print("\nUdział czasu (gest po histerezie):")
    for g, s in share.most_common():
        print(f"  {g:<10} {s:6.1f} s  {100 * s / dur:5.1f}%")

    # migotanie: ile razy zmienia się gest stabilny i surowy
    ch_stable = sum(a["gesture"] != b["gesture"] for a, b in zip(fr, fr[1:]))
    ch_raw = sum(a["raw"] != b["raw"] for a, b in zip(fr, fr[1:]))
    mins = max(dur / 60, 1e-9)
    print(f"\nZmiany gestu na minutę: surowy {ch_raw / mins:.1f}, po histerezie {ch_stable / mins:.1f}")

    stops = sum(1 for r in fr for e in r["events"] if "-> STOP" in e)
    print(f"Wejść w STOP: {stops}")
    for ax, unit in (("theta", "°"), ("r", " mm"), ("z", " mm"), ("yaw", "°")):
        vals = [r["robot"]["cyl"][ax] for r in fr]
        print(f"TCP {ax:<5}: zakres {min(vals):+8.1f}{unit} .. {max(vals):+8.1f}{unit}")
    grips = sum(1 for r in fr for e in r["events"] if e.startswith("CHWYTAK"))
    homes = sum(1 for r in fr for e in r["events"] if e.startswith("HOME"))
    limits = sum(1 for r in fr for e in r["events"] if e.startswith("LIMIT"))
    print(f"Zdarzenia: chwytak {grips}, HOME {homes}, limity przestrzeni {limits}")

    # skuteczność względem etykiet z klawiatury
    conf = defaultdict(Counter)
    label_since, last_label = None, None
    for r in fr:
        lab = r.get("expected")
        if lab != last_label:
            label_since, last_label = r["t"], lab
        if lab and r["t"] - label_since >= SETTLE_S:
            conf[lab][r["gesture"]] += 1
    if conf:
        print("\nSkuteczność (klatki po ustaleniu się, etykieta -> co wykryto):")
        for lab, c in conf.items():
            n = sum(c.values())
            ok = c.get(lab, 0)
            wrong = ", ".join(f"{g}:{k}" for g, k in c.most_common() if g != lab)
            print(f"  {lab:<10} {100 * ok / n:5.1f}%  (n={n})  błędne: {wrong or '-'}")

    # kalibracja: rozkład zgięć palców dla każdej etykiety
    bends = defaultdict(lambda: defaultdict(list))
    for r in fr:
        if r.get("expected") and "hand" in r:
            for finger, b in r["hand"]["bends"].items():
                bends[r["expected"]][finger].append(b)
    if bends:
        print("\nZgięcia palców [°] wg etykiety: p5 / mediana / p95 (do kalibracji progów)")
        for lab, per in bends.items():
            cells = "  ".join(f"{f}: {pct(v, 5):4.0f}/{pct(v, 50):4.0f}/{pct(v, 95):4.0f}"
                              for f, v in per.items())
            print(f"  {lab:<10} {cells}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1])
