"""Tests de bon fonctionnement : python -m unittest discover -s tests -v"""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "agent"))

import fit_reader  # noqa: E402


class LecteurFit(unittest.TestCase):
    def test_toutes_les_activites_se_lisent(self):
        fichiers = [p for p in (ROOT / "activities").iterdir()
                    if p.name.lower().endswith((".fit", ".fit.gz", ".gpx"))]
        self.assertGreater(len(fichiers), 0)
        for p in fichiers:
            r = fit_reader.read_activity(p)
            self.assertTrue(r, p.name)
            self.assertGreater(r["duree_s"], 0, p.name)
            self.assertGreaterEqual(r["distance_m"], 0, p.name)

    def test_fichier_invalide(self):
        with self.assertRaises(ValueError):
            fit_reader._decode_fit(b"pas un fichier fit du tout", {18})


class Profil(unittest.TestCase):
    def setUp(self):
        self.p = json.loads((ROOT / "profil" / "profil_sportif.json").read_text())

    def test_structure(self):
        for cle in ("periode", "regularite", "course", "velo", "natation", "donnees_manquantes"):
            self.assertIn(cle, self.p)

    def test_coherence(self):
        # les trois sports principaux ne peuvent pas dépasser le total des activités
        trois = self.p["velo"]["sorties"] + self.p["course"]["sorties"] + self.p["natation"]["seances"]
        self.assertLessEqual(trois, self.p["periode"]["activites"])
        self.assertAlmostEqual(sum(self.p["repartition_temps_pct"].values()), 100, delta=3)


class Outils(unittest.TestCase):
    def test_outils(self):
        import coach
        self.assertIn("periode", json.loads(coach.run_tool("get_profile", {})))
        self.assertIn("activites", json.loads(coach.run_tool("recent_activities", {"days": 30})))
        self.assertIn("semaines", json.loads(coach.run_tool("weekly_load", {"weeks": 4})))
        self.assertIn("erreur", json.loads(coach.run_tool("inconnu", {})))


if __name__ == "__main__":
    unittest.main()
