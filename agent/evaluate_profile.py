"""Calcule le profil sportif à partir de data/activites.csv et data/puissance.csv.

Sorties : profil/profil_sportif.json (lu par l'agent) et profil/profil_sportif.md.
Usage   : python agent/evaluate_profile.py [--data data] [--out profil] [--today AAAA-MM-JJ]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

TZ = "Europe/Paris"


def fmt_pace(minutes_per_km: float) -> str:
    m = int(minutes_per_km)
    s = int(round((minutes_per_km - m) * 60))
    if s == 60:
        m, s = m + 1, 0
    return f"{m}:{s:02d}/km"


def _round(x, n=1):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


def load(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    act = pd.read_csv(data_dir / "activites.csv")
    act["debut"] = pd.to_datetime(act["debut"], utc=True).dt.tz_convert(TZ)
    act["km"] = act["distance_m"] / 1000
    act["h"] = act["duree_s"] / 3600
    act["avec_gps"] = act["avec_gps"].fillna(False).astype(bool)
    pw = pd.read_csv(data_dir / "puissance.csv")
    pw["debut"] = pd.to_datetime(pw["debut"], utc=True).dt.tz_convert(TZ)
    return act, pw


def _quarter(s: pd.Series) -> pd.Series:
    return s.dt.tz_localize(None).dt.to_period("Q").astype(str)


def regularity(act: pd.DataFrame) -> dict:
    d = act.copy()
    d["semaine"] = d["debut"].dt.tz_localize(None).dt.to_period("W").dt.start_time
    weeks = pd.date_range(d["semaine"].min(), d["semaine"].max(), freq="W-MON")
    w = d.groupby("semaine").agg(n=("km", "size"), h=("h", "sum")).reindex(weeks, fill_value=0)
    last12 = w[w.index > w.index.max() - pd.Timedelta(days=365)]
    gaps = d["debut"].sort_values().diff().dt.days.dropna()
    return {
        "semaines_total": int(len(w)),
        "semaines_actives_pct": _round((w["n"] > 0).mean() * 100, 0),
        "seances_par_semaine": _round(w["n"].mean(), 2),
        "heures_par_semaine": _round(w["h"].mean(), 2),
        "12_derniers_mois": {
            "seances_par_semaine": _round(last12["n"].mean(), 2),
            "heures_par_semaine": _round(last12["h"].mean(), 2),
            "semaines_actives_pct": _round((last12["n"] > 0).mean() * 100, 0),
        },
        "plus_long_arret_jours": int(gaps.max()),
        "forme_recente": _recent_vs_before(w),
    }


def _recent_vs_before(w: pd.DataFrame) -> dict:
    last = w.iloc[-8:]
    before = w.iloc[-34:-8]
    return {
        "8_dernieres_semaines_h_par_sem": _round(last["h"].mean(), 2),
        "26_semaines_precedentes_h_par_sem": _round(before["h"].mean(), 2),
    }


def running(act: pd.DataFrame) -> dict:
    r = act[act["sport"] == "running"].copy()
    r["allure"] = r["duree_s"] / 60 / r["km"]
    # distance ronde + pas de GPS = saisie manuelle probable : exclue des allures
    r["manuel"] = (r["distance_m"] % 100 == 0) & (~r["avec_gps"])
    g = r[~r["manuel"]].copy()
    g["trimestre"] = _quarter(g["debut"])
    best = {}
    # meilleure allure par tranche de distance (une sortie par tranche)
    for lo, hi in ((5, 10), (10, 15), (15, 25), (25, 1000)):
        s = g[(g["km"] >= lo) & (g["km"] < hi)].sort_values("allure").head(1)
        if len(s):
            x = s.iloc[0]
            best[f"{lo}-{hi}km" if hi < 1000 else f">={lo}km"] = {
                "date": str(x["debut"].date()), "km": _round(x["km"]),
                "allure": fmt_pace(x["allure"]), "duree_min": _round(x["duree_s"] / 60, 0),
            }
    q = g.groupby("trimestre").agg(
        n=("km", "size"), km=("km", "sum"), allure=("allure", "median"),
        sortie_max_km=("km", "max"))
    longest = g.sort_values("km").iloc[-1]
    return {
        "sorties": int(len(r)),
        "sorties_saisie_manuelle_probable": int(r["manuel"].sum()),
        "km_total": _round(r["km"].sum(), 0),
        "allure_moyenne": fmt_pace(g["duree_s"].sum() / 60 / g["km"].sum()),
        "meilleures_allures": best,
        "plus_longue": {"date": str(longest["debut"].date()), "km": _round(longest["km"]),
                        "denivele_m": _round(longest["denivele_pos_m"], 0)},
        "par_trimestre": {k: {"sorties": int(v.n), "km": _round(v.km, 0),
                              "allure_mediane": fmt_pace(v.allure),
                              "sortie_max_km": _round(v.sortie_max_km)}
                          for k, v in q.iterrows()},
    }


def cycling(act: pd.DataFrame, pw: pd.DataFrame) -> dict:
    c = act[act["sport"] == "cycling"].copy()
    e = c[c["avec_gps"]].copy()
    e["vit"] = e["km"] / e["h"]
    e["trimestre"] = _quarter(e["debut"])
    pw = pw.copy()
    pw["trimestre"] = _quarter(pw["debut"])
    qp = pw.groupby("trimestre")["p20m"].max()
    q = e.groupby("trimestre").agg(
        n=("km", "size"), km=("km", "sum"), vit=("vit", "median"),
        sortie_med_km=("km", "median"), dplus_med=("denivele_pos_m", "median"))
    last_day = c["debut"].max()
    y = e[e["debut"] > last_day - pd.Timedelta(days=365)]
    long_ = e.sort_values("km").iloc[-1]
    climb = e.sort_values("denivele_pos_m").iloc[-1]
    return {
        "sorties": int(len(c)),
        "km_total": _round(c["km"].sum(), 0),
        "heures_total": _round(c["h"].sum(), 0),
        "denivele_total_m": _round(c["denivele_pos_m"].sum(), 0),
        "12_derniers_mois": {"sorties": int(len(y)), "km": _round(y["km"].sum(), 0),
                             "denivele_m": _round(y["denivele_pos_m"].sum(), 0),
                             "vitesse_mediane_kmh": _round(y["vit"].median())},
        "plus_longue": {"date": str(long_["debut"].date()), "km": _round(long_["km"]),
                        "denivele_m": _round(long_["denivele_pos_m"], 0)},
        "plus_gros_denivele": {"date": str(climb["debut"].date()), "km": _round(climb["km"]),
                               "denivele_m": _round(climb["denivele_pos_m"], 0)},
        "par_trimestre": {k: {"sorties": int(v.n), "km": _round(v.km, 0),
                              "vitesse_mediane_kmh": _round(v.vit),
                              "sortie_mediane_km": _round(v.sortie_med_km),
                              "denivele_median_m": _round(v.dplus_med, 0),
                              "meilleure_puissance_20min_w": _round(qp.get(k), 0)}
                          for k, v in q.iterrows()},
        "puissance": power(pw, last_day),
    }


def power(pw: pd.DataFrame, last_day) -> dict:
    y = pw[pw["debut"] > last_day - pd.Timedelta(days=365)]
    best = {k: _round(y[k].max(), 0) for k in ("p5s", "p1m", "p5m", "p20m", "p60m")}
    top3 = y["p20m"].dropna().sort_values(ascending=False).head(3)
    # méthode : 95 % de la médiane des 3 meilleures puissances 20 min (robuste à un pic isolé)
    ftp = 0.95 * float(top3.median()) if len(top3) == 3 else None
    return {
        "sorties_avec_puissance": int(len(pw)),
        "meilleures_12_mois_w": best,
        "meilleures_3_x_20min_w": [_round(x, 0) for x in top3],
        "seuil_estime_w": _round(ftp, 0),
        "seuil_methode": "95 % de la médiane des 3 meilleures puissances sur 20 min (12 derniers mois)",
        "avertissement": ("Estimation indicative : pas de poids dans les données (W/kg impossible) ; "
                          "le pic de 254 W sur 20 min vient d'une seule sortie."),
    }


def swimming(act: pd.DataFrame) -> dict:
    s = act[act["sport"] == "swimming"].copy()
    if s.empty:
        return {}
    s["p100"] = s["duree_s"] / (s["distance_m"] / 100) / 60
    return {
        "seances": int(len(s)), "km_total": _round(s["km"].sum()),
        "seance_moyenne_m": _round(s["distance_m"].mean(), 0),
        "seance_max_m": _round(s["distance_m"].max(), 0),
        "allure_mediane_100m": f"{int(s['p100'].median())}:{int(round((s['p100'].median() % 1) * 60)):02d}",
        "derniere_seance": str(s["debut"].max().date()),
    }


def build_profile(act: pd.DataFrame, pw: pd.DataFrame, today: str | None = None) -> dict:
    # on ignore la poignée d'activités isolées antérieures à la reprise régulière
    act = act[act["debut"] >= pd.Timestamp("2024-12-01", tz=TZ)].copy()
    last = act["debut"].max()
    today_ts = pd.Timestamp(today, tz=TZ) if today else pd.Timestamp.now(tz=TZ).normalize()
    tot_h = act.groupby("sport")["h"].sum()
    return {
        "periode": {"debut": str(act["debut"].min().date()), "fin": str(last.date()),
                    "activites": int(len(act)),
                    "jours_depuis_derniere_activite": int((today_ts - last.normalize()).days)},
        "repartition_temps_pct": {k: _round(v / tot_h.sum() * 100, 0) for k, v in tot_h.items()
                                  if v / tot_h.sum() >= 0.005},
        "regularite": regularity(act),
        "course": running(act),
        "velo": cycling(act, pw),
        "natation": swimming(act),
        "donnees_manquantes": [
            "Aucune fréquence cardiaque enregistrée (zones, charge et récupération non calculables).",
            "Poids et taille inconnus (pas de W/kg).",
            "Pas d'objectif ni de contraintes (blessures, disponibilité) fournis.",
        ],
    }


def render_markdown(p: dict) -> str:
    r, c, v, n = p["regularite"], p["course"], p["velo"], p["natation"]
    L = [
        "# Profil sportif", "",
        f"Période analysée : {p['periode']['debut']} → {p['periode']['fin']} "
        f"({p['periode']['activites']} activités). "
        f"Dernière activité il y a {p['periode']['jours_depuis_derniere_activite']} jours.", "",
        "## Répartition du temps", "",
        ", ".join(f"{k} {x:.0f} %" for k, x in p["repartition_temps_pct"].items() if x >= 0.5), "",
        "## Régularité", "",
        f"- {r['semaines_actives_pct']:.0f} % des semaines avec au moins une séance",
        f"- {r['seances_par_semaine']} séances et {r['heures_par_semaine']} h par semaine en moyenne",
        f"- 12 derniers mois : {r['12_derniers_mois']['seances_par_semaine']} séances, "
        f"{r['12_derniers_mois']['heures_par_semaine']} h par semaine",
        f"- Plus long arrêt : {r['plus_long_arret_jours']} jours",
        f"- Forme récente : {r['forme_recente']['8_dernieres_semaines_h_par_sem']} h par semaine "
        f"sur les 8 dernières semaines contre "
        f"{r['forme_recente']['26_semaines_precedentes_h_par_sem']} h sur les 26 précédentes", "",
        "## Vélo (sport principal)", "",
        f"- {v['sorties']} sorties, {v['km_total']:.0f} km, {v['heures_total']:.0f} h, "
        f"{v['denivele_total_m']:.0f} m D+",
        f"- 12 derniers mois : {v['12_derniers_mois']['km']:.0f} km, "
        f"{v['12_derniers_mois']['denivele_m']:.0f} m D+, "
        f"vitesse médiane {v['12_derniers_mois']['vitesse_mediane_kmh']} km/h",
        f"- Plus longue sortie : {v['plus_longue']['km']} km "
        f"({v['plus_longue']['denivele_m']:.0f} m D+) le {v['plus_longue']['date']}",
        f"- Seuil estimé : {v['puissance']['seuil_estime_w']:.0f} W "
        f"({v['puissance']['seuil_methode']})",
        f"- Meilleures puissances 12 mois : {v['puissance']['meilleures_12_mois_w']}", "",
        "## Course à pied", "",
        f"- {c['sorties']} sorties, {c['km_total']:.0f} km, allure moyenne {c['allure_moyenne']}",
        f"- {c['sorties_saisie_manuelle_probable']} sorties sans GPS à distance ronde "
        "(saisie manuelle probable), exclues des allures",
        f"- Plus longue : {c['plus_longue']['km']} km ({c['plus_longue']['denivele_m']:.0f} m D+) "
        f"le {c['plus_longue']['date']}",
    ]
    for k, b in c["meilleures_allures"].items():
        L.append(f"- Meilleure allure sur {k} : {b['allure']} ({b['km']} km, {b['date']})")
    if n:
        L += ["", "## Natation", "",
              f"- {n['seances']} séances, {n['km_total']} km, médiane {n['allure_mediane_100m']}/100 m, "
              f"dernière séance le {n['derniere_seance']}"]
    L += ["", "## Données manquantes", ""] + [f"- {x}" for x in p["donnees_manquantes"]]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data", type=Path)
    ap.add_argument("--out", default="profil", type=Path)
    ap.add_argument("--today", default=None, help="date du jour AAAA-MM-JJ (défaut : aujourd'hui)")
    a = ap.parse_args()
    act, pw = load(a.data)
    p = build_profile(act, pw, a.today)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "profil_sportif.json").write_text(json.dumps(p, ensure_ascii=False, indent=2))
    (a.out / "profil_sportif.md").write_text(render_markdown(p))
    print(f"Profil écrit dans {a.out}/")


if __name__ == "__main__":
    main()
