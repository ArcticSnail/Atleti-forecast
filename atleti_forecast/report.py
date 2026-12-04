"""Writes latest.json, latest.md and the forecast block inside README.md."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

START, END = "<!-- FORECAST:START -->", "<!-- FORECAST:END -->"
COMP_NAMES = {"PD": "La Liga", "CL": "Champions League", "CDR": "Copa del Rey", "SA": "Serie A"}


def _bar(p: float, width: int = 20) -> str:
    return "█" * round(p * width)


def render_markdown(team_name: str, forecasts, last_match: dict | None, generated_at: str, accuracy: dict) -> str:
    lines = [f"### Next {len(forecasts)} matches: {team_name}", ""]
    if last_match:
        lines += [f"_Updated after **{last_match['summary']}** · generated {generated_at[:16].replace('T', ' ')} UTC_", ""]
    lines += ["| Date (UTC) | Competition | Opponent | Venue | Win | Draw | Loss | Likely score |",
              "|---|---|---|---|---:|---:|---:|:---:|"]
    for f in forecasts:
        when = pd.Timestamp(f.utc_date).strftime("%a %d %b %H:%M")
        lines.append(
            f"| {when} | {COMP_NAMES.get(f.competition, f.competition)} | {f.opponent} | {f.venue} "
            f"| **{f.p_win:.0%}** | {f.p_draw:.0%} | {f.p_loss:.0%} | {f.likely_score} |"
        )
    lines += ["", "```"]
    for f in forecasts:
        lines.append(f"{f.opponent[:22]:<22} W {_bar(f.p_win):<20} {f.p_win:>4.0%}")
        lines.append(f"{'':<22} D {_bar(f.p_draw):<20} {f.p_draw:>4.0%}")
        lines.append(f"{'':<22} L {_bar(f.p_loss):<20} {f.p_loss:>4.0%}")
    lines.append("```")
    if accuracy.get("n"):
        lines += ["", f"Track record: {accuracy['n']} scored forecasts, mean Brier score "
                      f"**{accuracy['brier']}** (lower is better; a coin-flip 1/3 each scores 0.667)."]
    notes = [f"{f.opponent}: {f.note}" for f in forecasts if f.note]
    if notes:
        lines += ["", "Notes: " + " · ".join(notes)]
    return "\n".join(lines) + "\n"


def write_outputs(settings, forecasts, last_match, generated_at: str, accuracy: dict) -> str:
    md = render_markdown(settings.team_name, forecasts, last_match, generated_at, accuracy)
    settings.latest_json.parent.mkdir(parents=True, exist_ok=True)
    settings.latest_json.write_text(json.dumps({
        "team": settings.team_name,
        "generated_at": generated_at,
        "after_match": last_match,
        "accuracy": accuracy,
        "forecasts": [f.to_dict() for f in forecasts],
    }, indent=2, ensure_ascii=False) + "\n")
    settings.latest_md.write_text(md)
    update_readme(settings.readme, md)
    return md


def update_readme(readme: Path, block: str) -> None:
    if not readme.exists():
        return
    text = readme.read_text()
    if START not in text or END not in text:
        return
    new = re.sub(re.escape(START) + r".*?" + re.escape(END), f"{START}\n{block}{END}", text, flags=re.S)
    readme.write_text(new)
