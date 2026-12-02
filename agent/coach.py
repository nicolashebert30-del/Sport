"""Agent coach sportif : Claude + outils qui lisent ton historique d'entraînement.

Prérequis : `pip install anthropic pandas numpy`, variable d'environnement ANTHROPIC_API_KEY,
et les données générées (python agent/build_dataset.py puis python agent/evaluate_profile.py).

Usage :
  python agent/coach.py                  # discussion interactive
  python agent/coach.py "Où j'en suis ?" # une seule question
  python agent/coach.py --test-tools     # vérifie les outils sans appeler l'API
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PROFIL = ROOT / "profil" / "profil_sportif.json"
SYSTEM = (Path(__file__).parent / "prompts" / "system.md").read_text(encoding="utf-8")
MODEL = os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5")
TZ = "Europe/Paris"

TOOLS = [
    {
        "name": "get_profile",
        "description": "Renvoie le profil sportif calculé (régularité, vélo, puissance, course, "
                       "natation, données manquantes). À appeler avant toute évaluation de niveau.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "recent_activities",
        "description": "Liste les dernières activités (date, sport, durée, distance, dénivelé).",
        "input_schema": {
            "type": "object",
            "properties": {
                "days": {"type": "integer", "description": "Fenêtre en jours à partir de la "
                         "dernière activité enregistrée (défaut 30)."},
                "sport": {"type": "string", "enum": ["cycling", "running", "swimming", "walking"]},
                "limit": {"type": "integer", "description": "Nombre maximal de lignes (défaut 20)."},
            },
        },
    },
    {
        "name": "weekly_load",
        "description": "Volume par semaine (séances, heures, km, D+) sur les dernières semaines.",
        "input_schema": {"type": "object", "properties": {
            "weeks": {"type": "integer", "description": "Nombre de semaines (défaut 8)."}}},
    },
]


def _activities() -> pd.DataFrame:
    df = pd.read_csv(DATA / "activites.csv")
    df["debut"] = pd.to_datetime(df["debut"], utc=True).dt.tz_convert(TZ)
    df["km"] = df["distance_m"] / 1000
    df["h"] = df["duree_s"] / 3600
    return df.sort_values("debut")


def get_profile() -> str:
    return PROFIL.read_text(encoding="utf-8")


def recent_activities(days: int = 30, sport: str | None = None, limit: int = 20) -> str:
    df = _activities()
    df = df[df["debut"] > df["debut"].max() - pd.Timedelta(days=days)]
    if sport:
        df = df[df["sport"] == sport]
    rows = [
        {"date": r.debut.strftime("%Y-%m-%d %H:%M"), "sport": r.sport,
         "duree_min": round(r.duree_s / 60), "km": round(r.km, 1),
         "denivele_m": None if pd.isna(r.denivele_pos_m) else round(r.denivele_pos_m)}
        for r in df.tail(limit).itertuples()
    ]
    return json.dumps({"derniere_activite_enregistree": str(_activities()["debut"].max().date()),
                       "activites": rows}, ensure_ascii=False)


def weekly_load(weeks: int = 8) -> str:
    df = _activities()
    df["semaine"] = df["debut"].dt.tz_localize(None).dt.to_period("W").dt.start_time
    # on va jusqu'à la semaine en cours : les semaines vides après la dernière activité comptent
    current = pd.Timestamp.now(tz=TZ).tz_localize(None).to_period("W").start_time
    end = max(df["semaine"].max(), current)
    idx = pd.date_range(end - pd.Timedelta(weeks=weeks - 1), end, freq="W-MON")
    w = (df.groupby("semaine").agg(seances=("km", "size"), heures=("h", "sum"), km=("km", "sum"),
                                   dplus=("denivele_pos_m", "sum")).reindex(idx, fill_value=0))
    out = [{"semaine_du": str(i.date()), "seances": int(r.seances), "heures": round(r.heures, 1),
            "km": round(r.km), "denivele_m": round(r.dplus)} for i, r in w.iterrows()]
    return json.dumps({
        "derniere_activite_enregistree": str(df["debut"].max().date()),
        "note": "Les semaines à 0 après cette date signifient soit un arrêt, soit un export de "
                "données pas à jour : à confirmer avec la personne.",
        "semaines": out}, ensure_ascii=False)


def run_tool(name: str, args: dict) -> str:
    fn = {"get_profile": get_profile, "recent_activities": recent_activities,
          "weekly_load": weekly_load}.get(name)
    if fn is None:
        return json.dumps({"erreur": f"outil inconnu : {name}"})
    try:
        return fn(**args)
    except Exception as e:  # l'agent voit l'erreur et peut s'adapter
        return json.dumps({"erreur": f"{type(e).__name__}: {e}"})


def ask(client, messages: list[dict]) -> str:
    """Boucle d'agent : appelle Claude tant qu'il demande des outils."""
    while True:
        resp = client.messages.create(model=MODEL, max_tokens=2000, system=SYSTEM,
                                      tools=TOOLS, messages=messages)
        messages.append({"role": "assistant", "content": resp.content})
        if resp.stop_reason != "tool_use":
            return "".join(b.text for b in resp.content if b.type == "text")
        results = [{"type": "tool_result", "tool_use_id": b.id,
                    "content": run_tool(b.name, b.input)}
                   for b in resp.content if b.type == "tool_use"]
        messages.append({"role": "user", "content": results})


def test_tools() -> None:
    for name, args in [("get_profile", {}), ("recent_activities", {"days": 14}),
                       ("weekly_load", {"weeks": 4}), ("recent_activities", {"sport": "golf"})]:
        out = run_tool(name, args)
        print(f"--- {name} {args}\n{out[:300]}{'…' if len(out) > 300 else ''}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("question", nargs="?")
    ap.add_argument("--test-tools", action="store_true")
    a = ap.parse_args()
    if a.test_tools:
        return test_tools()
    try:
        import anthropic
    except ImportError:
        sys.exit("Installe le SDK : pip install anthropic")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("Définis la variable d'environnement ANTHROPIC_API_KEY.")
    client = anthropic.Anthropic()
    messages: list[dict] = []
    if a.question:
        messages.append({"role": "user", "content": a.question})
        print(ask(client, messages))
        return
    print("Coach prêt. Ligne vide pour quitter.")
    while (q := input("\nToi > ").strip()):
        messages.append({"role": "user", "content": q})
        print("\nCoach >", ask(client, messages))


if __name__ == "__main__":
    main()
