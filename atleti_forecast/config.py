"""Central settings. Everything can be overridden with environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _env_list(name: str, default: str) -> list[str]:
    return [x.strip() for x in os.getenv(name, default).split(",") if x.strip()]


@dataclass
class Settings:
    # football-data.org id of Club Atlético de Madrid
    team_id: int = int(os.getenv("TEAM_ID", "78"))
    team_name: str = os.getenv("TEAM_NAME", "Atlético Madrid")

    # football-data.org API (free tier: register at https://www.football-data.org/client/register)
    api_key: str | None = os.getenv("FOOTBALL_DATA_API_KEY")
    api_base: str = os.getenv("FOOTBALL_DATA_API_BASE", "https://api.football-data.org/v4")
    # Competitions used to train the Dixon-Coles model (PD = La Liga, CL = Champions League)
    training_competitions: list[str] = field(default_factory=lambda: _env_list("TRAINING_COMPETITIONS", "PD,CL"))
    training_seasons_back: int = int(os.getenv("TRAINING_SEASONS_BACK", "2"))

    # ClubElo (free, no key) covers every European club, incl. cup opponents
    clubelo_base: str = os.getenv("CLUBELO_BASE", "http://api.clubelo.com")
    use_elo: bool = os.getenv("USE_ELO", "1") != "0"

    # Model knobs
    n_fixtures: int = int(os.getenv("N_FIXTURES", "3"))
    half_life_days: float = float(os.getenv("HALF_LIFE_DAYS", "240"))  # time decay of old matches
    ridge: float = float(os.getenv("RIDGE", "1.0"))                    # shrinks low-sample teams to average
    dc_weight: float = float(os.getenv("DC_WEIGHT", "0.6"))           # share of Dixon-Coles in the blend
    elo_home_adv: float = float(os.getenv("ELO_HOME_ADV", "65"))      # Elo points for playing at home

    # Output locations
    state_file: Path = ROOT / "data" / "state.json"
    aliases_file: Path = ROOT / "data" / "elo_aliases.json"
    latest_json: Path = ROOT / "predictions" / "latest.json"
    latest_md: Path = ROOT / "predictions" / "latest.md"
    history_csv: Path = ROOT / "predictions" / "history.csv"
    readme: Path = ROOT / "README.md"
