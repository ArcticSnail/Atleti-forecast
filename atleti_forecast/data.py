"""Data access: football-data.org (fixtures + results) and ClubElo (ratings)."""
from __future__ import annotations

import io
import json
import re
import time
import unicodedata
from datetime import date, datetime, timezone
from difflib import get_close_matches
from pathlib import Path

import pandas as pd
import requests

MATCH_COLUMNS = [
    "match_id", "utc_date", "competition", "stage", "status",
    "home_id", "home_name", "home_short", "away_id", "away_name", "away_short",
    "home_goals", "away_goals",
]


class FootballDataClient:
    """Tiny wrapper around the football-data.org v4 API with free-tier rate limiting."""

    def __init__(self, api_key: str, base: str, min_interval: float = 6.5, session=None):
        if not api_key:
            raise ValueError(
                "FOOTBALL_DATA_API_KEY is not set. Get a free key at "
                "https://www.football-data.org/client/register (or run with --demo)."
            )
        self.base = base.rstrip("/")
        self.session = session or requests.Session()
        self.session.headers.update({"X-Auth-Token": api_key})
        self.min_interval = min_interval  # free tier allows 10 requests / minute
        self._last_call = 0.0

    def _get(self, path: str, params: dict | None = None) -> dict:
        wait = self.min_interval - (time.monotonic() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        for attempt in range(3):
            self._last_call = time.monotonic()
            resp = self.session.get(f"{self.base}{path}", params=params, timeout=30)
            if resp.status_code == 429:  # rate limited: back off and retry
                time.sleep(int(resp.headers.get("X-RequestCounter-Reset", 60)) + 1)
                continue
            resp.raise_for_status()
            return resp.json()
        resp.raise_for_status()
        return {}

    def team_matches(self, team_id: int, **params) -> pd.DataFrame:
        return matches_to_frame(self._get(f"/teams/{team_id}/matches", params).get("matches", []))

    def competition_matches(self, code: str, season: int | None = None, status: str = "FINISHED") -> pd.DataFrame:
        params = {"status": status}
        if season is not None:
            params["season"] = season
        return matches_to_frame(self._get(f"/competitions/{code}/matches", params).get("matches", []))


def _goals(score: dict) -> tuple[float | None, float | None]:
    """90-minute score: ignore extra time and penalties so W/D/L means the regular-time result."""
    part = score.get("regularTime") or score.get("fullTime") or {}
    return part.get("home"), part.get("away")


def matches_to_frame(matches: list[dict]) -> pd.DataFrame:
    rows = []
    for m in matches:
        hg, ag = _goals(m.get("score", {}))
        rows.append({
            "match_id": m["id"],
            "utc_date": m["utcDate"],
            "competition": (m.get("competition") or {}).get("code") or (m.get("competition") or {}).get("name"),
            "stage": m.get("stage"),
            "status": m.get("status"),
            "home_id": m["homeTeam"].get("id"),
            "home_name": m["homeTeam"].get("name"),
            "home_short": m["homeTeam"].get("shortName"),
            "away_id": m["awayTeam"].get("id"),
            "away_name": m["awayTeam"].get("name"),
            "away_short": m["awayTeam"].get("shortName"),
            "home_goals": hg,
            "away_goals": ag,
        })
    df = pd.DataFrame(rows, columns=MATCH_COLUMNS)
    if not df.empty:
        df["utc_date"] = pd.to_datetime(df["utc_date"], utc=True)
    return df


def current_season_start_year(today: date | None = None) -> int:
    today = today or datetime.now(timezone.utc).date()
    return today.year if today.month >= 7 else today.year - 1


def load_training_matches(client: FootballDataClient, competitions: list[str], seasons_back: int,
                          extra: pd.DataFrame | None = None, log=print) -> pd.DataFrame:
    """Finished matches from the given competitions for the current and previous seasons."""
    start = current_season_start_year()
    frames = [] if extra is None else [extra]
    for code in competitions:
        for season in range(start - seasons_back, start + 1):
            try:
                frames.append(client.competition_matches(code, season=season))
            except requests.HTTPError as exc:  # free tier may not include every past season
                log(f"  ! skipped {code} {season}: {exc}")
    df = pd.concat([f for f in frames if not f.empty], ignore_index=True) if frames else pd.DataFrame(columns=MATCH_COLUMNS)
    df = df[df["status"] == "FINISHED"].dropna(subset=["home_goals", "away_goals", "home_id", "away_id"])
    return df.drop_duplicates("match_id").sort_values("utc_date").reset_index(drop=True)


# ----------------------------------------------------------------------------- ClubElo

_STOPWORDS = {"fc", "cf", "club", "de", "sad", "ac", "afc", "sc", "sv", "fk", "cd", "ud", "rcd", "rc",
              "real", "deportivo", "the", "calcio", "football", "futbol", "as", "ss", "ssc", "1", "1.", "bc"}


def normalize(name: str) -> str:
    name = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode().lower()
    tokens = [t for t in re.split(r"[^a-z0-9]+", name) if t and t not in _STOPWORDS]
    return " ".join(tokens)


def fetch_clubelo(base: str, on: date | None = None, session=None) -> pd.DataFrame:
    on = on or datetime.now(timezone.utc).date()
    resp = (session or requests).get(f"{base.rstrip('/')}/{on.isoformat()}", timeout=30)
    resp.raise_for_status()
    return pd.read_csv(io.StringIO(resp.text))[["Club", "Country", "Elo"]]


class EloLookup:
    """Maps football-data.org team names onto ClubElo club names."""

    def __init__(self, ratings: pd.DataFrame, aliases: dict[str, str] | None = None):
        self.ratings = dict(zip(ratings["Club"], ratings["Elo"]))
        self.by_norm = {normalize(c): c for c in ratings["Club"]}
        self.aliases = aliases or {}

    @classmethod
    def from_files(cls, ratings: pd.DataFrame, aliases_file: Path) -> "EloLookup":
        aliases = json.loads(aliases_file.read_text()) if aliases_file.exists() else {}
        return cls(ratings, aliases)

    def club_for(self, *names: str | None) -> str | None:
        for n in names:
            if n and n in self.aliases and self.aliases[n] in self.ratings:
                return self.aliases[n]
        norms = [normalize(n) for n in names if n]
        for n in norms:                                   # exact normalized match
            if n in self.by_norm:
                return self.by_norm[n]
        for n in norms:                                   # whole-word containment, longest wins
            hits = [k for k in self.by_norm if k and re.search(rf"\b{re.escape(k)}\b", n)]
            if hits:
                return self.by_norm[max(hits, key=len)]
        for n in norms:                                   # fuzzy fallback
            close = get_close_matches(n, list(self.by_norm), n=1, cutoff=0.8)
            if close:
                return self.by_norm[close[0]]
        return None

    def elo(self, *names: str | None) -> float | None:
        club = self.club_for(*names)
        return None if club is None else float(self.ratings[club])
