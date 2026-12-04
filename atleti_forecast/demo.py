"""Synthetic data so the whole pipeline can run without an API key (used by --demo and the tests)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import MATCH_COLUMNS, EloLookup

ATLETI = (78, "Club Atlético de Madrid", "Atleti")
LALIGA = [ATLETI, (86, "Real Madrid CF", "Real Madrid"), (81, "FC Barcelona", "Barça"),
          (90, "Real Betis Balompié", "Real Betis"), (94, "Villarreal CF", "Villarreal"),
          (92, "Real Sociedad de Fútbol", "Real Sociedad"), (77, "Athletic Club", "Athletic"),
          (95, "Valencia CF", "Valencia"), (558, "RC Celta de Vigo", "Celta"), (559, "Sevilla FC", "Sevilla"),
          (82, "Getafe CF", "Getafe"), (87, "Rayo Vallecano de Madrid", "Rayo Vallecano"),
          (79, "CA Osasuna", "Osasuna"), (298, "Girona FC", "Girona"), (89, "RCD Mallorca", "Mallorca"),
          (264, "Deportivo Alavés", "Alavés"), (80, "RCD Espanyol de Barcelona", "Espanyol"),
          (285, "Elche CF", "Elche"), (88, "Levante UD", "Levante"), (1048, "Real Oviedo", "Oviedo")]
FOREIGN = [(5, "FC Bayern München", "Bayern"), (65, "Manchester City FC", "Man City"),
           (64, "Liverpool FC", "Liverpool"), (108, "FC Internazionale Milano", "Inter")]
ELO = {"Atletico": 1880, "Real Madrid": 1960, "Barcelona": 1950, "Betis": 1750, "Villarreal": 1780,
       "Sociedad": 1720, "Bilbao": 1770, "Valencia": 1660, "Celta": 1680, "Sevilla": 1690, "Getafe": 1640,
       "Rayo Vallecano": 1660, "Osasuna": 1650, "Girona": 1640, "Mallorca": 1630, "Alaves": 1610,
       "Espanyol": 1640, "Elche": 1600, "Levante": 1590, "Oviedo": 1570,
       "Bayern": 1990, "Man City": 1960, "Liverpool": 1980, "Inter": 1940}


def _row(mid, date, comp, h, a, hg, ag, status="FINISHED", stage="REGULAR_SEASON"):
    return dict(zip(MATCH_COLUMNS, [mid, date, comp, stage, status, h[0], h[1], h[2], a[0], a[1], a[2], hg, ag]))


def synthetic_season(now: pd.Timestamp, seed: int = 7):
    """Two seasons of La Liga + some Champions League, plus Atlético's next three fixtures."""
    rng = np.random.default_rng(seed)
    teams = LALIGA + FOREIGN
    strength = {t[0]: rng.normal(0, 0.25) for t in teams}
    strength.update({78: 0.45, 86: 0.6, 81: 0.6, 5: 0.65, 65: 0.6, 64: 0.65, 108: 0.55})
    rows, mid = [], 100000
    start = now - pd.Timedelta(days=520)
    for season in range(2):
        for rnd, (i, j) in enumerate((i, j) for i in range(20) for j in range(20) if i != j):
            date = start + pd.Timedelta(days=season * 365 + (rnd % 38) * 7 + rng.integers(0, 3))
            if date >= now - pd.Timedelta(days=1):
                continue
            h, a = LALIGA[i], LALIGA[j]
            lh = np.exp(0.2 + strength[h[0]] - strength[a[0]] * 0.8 + 0.1)
            la = np.exp(strength[a[0]] - strength[h[0]] * 0.8 + 0.1)
            mid += 1
            rows.append(_row(mid, date, "PD", h, a, rng.poisson(lh), rng.poisson(la)))
        for k, f in enumerate(FOREIGN):  # a couple of Champions League games
            date = start + pd.Timedelta(days=season * 365 + 60 + k * 14)
            for h, a in ((ATLETI, f), (f, LALIGA[1 + k])):
                lh = np.exp(0.2 + strength[h[0]] - strength[a[0]] * 0.8 + 0.1)
                la = np.exp(strength[a[0]] - strength[h[0]] * 0.8 + 0.1)
                mid += 1
                rows.append(_row(mid, date, "CL", h, a, rng.poisson(lh), rng.poisson(la), stage="LEAGUE_STAGE"))
    upcoming = [(LALIGA[5], ATLETI, "PD", 3), (ATLETI, FOREIGN[0], "CL", 6), (ATLETI, LALIGA[2], "PD", 10)]
    for k, (h, a, comp, days) in enumerate(upcoming):
        rows.append(_row(900000 + k, now + pd.Timedelta(days=days, hours=20), comp, h, a, None, None,
                         status="TIMED"))
    df = pd.DataFrame(rows, columns=MATCH_COLUMNS)
    df["utc_date"] = pd.to_datetime(df["utc_date"], utc=True)
    return df


class DemoSource:
    def __init__(self, now: pd.Timestamp | None = None):
        self.all = synthetic_season(now or pd.Timestamp.now(tz="UTC"))

    def team_matches(self):
        return self.all[(self.all["home_id"] == 78) | (self.all["away_id"] == 78)].reset_index(drop=True)

    def training_matches(self, team_matches):
        return self.all[self.all["status"] == "FINISHED"].reset_index(drop=True)

    def elo(self):
        return EloLookup(pd.DataFrame({"Club": list(ELO), "Elo": list(ELO.values())}),
                         aliases={"Athletic Club": "Bilbao"})
