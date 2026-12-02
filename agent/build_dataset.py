"""Construit les tableaux de travail à partir des fichiers bruts de `activities/`.

Sorties (sans aucune coordonnée GPS, donc sans localisation de domicile) :
  data/activites.csv  : une ligne par activité (résumé de session)
  data/puissance.csv  : meilleures puissances moyennes par sortie vélo avec capteur

Usage : python agent/build_dataset.py [--activities activities] [--out data]
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import fit_reader

TZ = "Europe/Paris"
WINDOWS = {"p5s": 5, "p1m": 60, "p5m": 300, "p20m": 1200, "p60m": 3600}


def power_stats(recs: list[dict]) -> dict | None:
    """Meilleures puissances moyennes et puissance normalisée d'une sortie."""
    t = np.array([m.get(253, np.nan) for m in recs], float)
    p = np.array([m.get(7, np.nan) for m in recs], float)
    ok = ~np.isnan(t) & ~np.isnan(p)
    if ok.sum() < 600:
        return None
    t, p = t[ok], p[ok]
    grid = np.arange(t[0], t[-1] + 1)
    idx = np.searchsorted(t, grid, side="right") - 1
    # on garde la dernière valeur si le trou est <= 5 s, sinon 0 W (arrêt)
    s = np.where(grid - t[idx] <= 5, p[idx], 0.0)
    cs = np.concatenate([[0], np.cumsum(s)])
    out = {
        "debut": datetime.fromtimestamp(t[0] + fit_reader.FIT_EPOCH, tz=timezone.utc),
        "duree_h": len(s) / 3600,
        "puissance_moy": float(s.mean()),
    }
    roll = pd.Series(s).rolling(30).mean().dropna()
    out["puissance_norm"] = float((roll**4).mean() ** 0.25) if len(roll) else np.nan
    for name, w in WINDOWS.items():
        out[name] = float(((cs[w:] - cs[:-w]) / w).max()) if len(s) >= w else np.nan
    return out


def build(activities_dir: Path, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, prows = [], []
    for path in sorted(activities_dir.iterdir()):
        name = path.name.lower()
        if not name.endswith((".fit", ".fit.gz", ".gpx", ".gpx.gz")):
            continue
        row = fit_reader.read_activity(path)
        if not row:
            continue
        if name.endswith((".fit", ".fit.gz")):
            recs = [m for g, m in fit_reader.read_messages(path, {20}) if g == 20]
            row["avec_gps"] = any(0 in m for m in recs)
            ps = power_stats(recs)
            if ps:
                row["puissance_moy"] = ps["puissance_moy"]
                prows.append({"fichier": path.name, **ps})
        rows.append(row)
    act = pd.DataFrame(rows)
    act["debut"] = pd.to_datetime(act["debut"], utc=True).dt.tz_convert(TZ)
    act = act.sort_values("debut").reset_index(drop=True)
    pw = pd.DataFrame(prows)
    if len(pw):
        pw["debut"] = pd.to_datetime(pw["debut"], utc=True).dt.tz_convert(TZ)
        pw = pw.sort_values("debut").reset_index(drop=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    act.to_csv(out_dir / "activites.csv", index=False)
    pw.to_csv(out_dir / "puissance.csv", index=False)
    return act, pw


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--activities", default="activities", type=Path)
    ap.add_argument("--out", default="data", type=Path)
    a = ap.parse_args()
    act, pw = build(a.activities, a.out)
    print(f"{len(act)} activités, {len(pw)} sorties avec puissance -> {a.out}/")


if __name__ == "__main__":
    main()
