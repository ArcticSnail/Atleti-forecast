"""One run: check for a newly finished match, and if there is one, refit and re-forecast."""
from __future__ import annotations

import math
from datetime import datetime, timezone

import pandas as pd

from .config import Settings
from .data import EloLookup, FootballDataClient, fetch_clubelo, load_training_matches
from .forecast import forecast_fixture, upcoming_fixtures
from .models.dixon_coles import DixonColes
from .report import write_outputs
from .tracking import (accuracy_summary, append_forecasts, latest_finished, load_history, load_state,
                       save_state, settle)


class LiveSource:
    """Real data from football-data.org and ClubElo."""

    def __init__(self, settings: Settings, log=print):
        self.s, self.log = settings, log
        self.client = FootballDataClient(settings.api_key, settings.api_base)

    def team_matches(self) -> pd.DataFrame:
        return self.client.team_matches(self.s.team_id)

    def training_matches(self, team_matches: pd.DataFrame) -> pd.DataFrame:
        # Atlético's own cup games are added too, so every competition they play informs their rating
        return load_training_matches(self.client, self.s.training_competitions, self.s.training_seasons_back,
                                     extra=team_matches, log=self.log)

    def elo(self) -> EloLookup | None:
        if not self.s.use_elo:
            return None
        try:
            return EloLookup.from_files(fetch_clubelo(self.s.clubelo_base), self.s.aliases_file)
        except Exception as exc:  # ClubElo is a bonus; carry on without it
            self.log(f"  ! ClubElo unavailable ({exc}); using Dixon-Coles only")
            return None


def describe(match: pd.Series, team_id: int) -> str:
    atl_home = int(match["home_id"]) == team_id
    opp = match["away_short"] or match["away_name"] if atl_home else match["home_short"] or match["home_name"]
    hg, ag = int(match["home_goals"]), int(match["away_goals"])
    us, them = (hg, ag) if atl_home else (ag, hg)
    return f"{'vs' if atl_home else 'at'} {opp} {us}-{them} ({match['competition']})"


def run(settings: Settings, source=None, force: bool = False, dry_run: bool = False,
        now: pd.Timestamp | None = None, log=print) -> bool:
    """Returns True if a new forecast was produced."""
    source = source or LiveSource(settings, log)
    now = now or pd.Timestamp.now(tz="UTC")

    log("Fetching Atlético's matches…")
    team_matches = source.team_matches()
    last = latest_finished(team_matches)
    state = load_state(settings.state_file)
    last_id = None if last is None else int(last["match_id"])

    if not force and last_id is not None and state.get("last_finished_match_id") == last_id:
        log(f"No new finished match since {state.get('last_finished_match', {}).get('summary')}. Nothing to do.")
        return False
    if last is not None:
        log(f"New result detected: {describe(last, settings.team_id)}")

    log("Loading training data…")
    training = source.training_matches(team_matches)
    log(f"  {len(training)} finished matches, {training['home_id'].nunique()} teams")
    dc = DixonColes(settings.half_life_days, settings.ridge).fit(training, as_of=now)
    log(f"  Dixon-Coles fitted: home teams score x{math.exp(dc.home_adv):.2f} more, rho {dc.rho:+.3f}")
    elo = source.elo()

    fixtures = upcoming_fixtures(team_matches, settings.n_fixtures, now)
    if fixtures.empty:
        log("No upcoming fixtures announced yet.")
        return False
    forecasts = [forecast_fixture(fx, settings.team_id, dc, elo, settings.dc_weight, settings.elo_home_adv)
                 for _, fx in fixtures.iterrows()]

    generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    last_info = None if last is None else {
        "match_id": last_id, "utc_date": pd.Timestamp(last["utc_date"]).isoformat(),
        "summary": describe(last, settings.team_id),
    }
    history = settle(load_history(settings.history_csv), team_matches, settings.team_id)
    history = append_forecasts(history, forecasts, generated_at, last_id)
    accuracy = accuracy_summary(history)

    if dry_run:
        from .report import render_markdown
        log("\n" + render_markdown(settings.team_name, forecasts, last_info, generated_at, accuracy))
        return True

    settings.history_csv.parent.mkdir(parents=True, exist_ok=True)
    history.to_csv(settings.history_csv, index=False)
    md = write_outputs(settings, forecasts, last_info, generated_at, accuracy)
    save_state(settings.state_file, {"last_finished_match_id": last_id, "last_finished_match": last_info,
                                     "updated_at": generated_at})
    log("\n" + md)
    return True
