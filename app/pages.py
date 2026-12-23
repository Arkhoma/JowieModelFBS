"""What each page shows, independent of how it's served.

The live FastAPI app (app.main) and the GitHub Pages export
(tools/build_static_site.py) render the same templates with the same
context, built here. The only thing that differs between the two sites
is the URL scheme, carried by one `SiteUrls` value per site -- so a new
page type is one new field there, not a new keyword threaded through
every call (which is how the old `team_url=None` sentinel happened).
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from typing import Callable
from urllib.parse import quote

from markupsafe import Markup, escape

from app.form_view import team_form_context
from app.logo_view import conference_logo, logo_config, team_logo
from app.scenario_view import key_games, n_sims, record_view, slate, team_path
from cfbrank.games import (
    available_seasons, awaiting_scores, fbs_seasons, fbs_teams,
    load_remaining_schedule, load_season, season_teams,
)
from cfbrank.logos import team_logo_id
from cfbrank.odds_history import (
    SPARK_HEIGHT, SPARK_WIDTH, load_history, odds_traces,
)
from cfbrank.bracket import bracket_data, build_bracket, cfp_results
from cfbrank.static_export import win_model_payload
from cfbrank.time_machine import season_snapshot


@dataclass(frozen=True, slots=True)
class SiteUrls:
    """Where every page lives on one site. Templates see these as
    nav / rank_url / team_url / predict_url / playoff_url / conferences_url."""

    nav: dict                    # home, about, static, time_machine, slate, search_index
    rank: Callable[[int, str], str]        # (season, sort)
    team: Callable[[str, int], str]        # (team, season)
    predict: Callable[[int], str]          # (season)
    playoff: Callable[[int], str]          # (season)
    conferences: Callable[[int], str]      # (season)


LIVE_URLS = SiteUrls(
    nav={"home": "/", "about": "/about", "static": "/static",
         "time_machine": "/time-machine", "slate": "/slate",
         "search_index": "/search-index.json"},
    rank=lambda season, sort: f"/?season={season}&sort={sort}",
    team=lambda team, season: f"/team/{quote(team)}?season={season}",
    predict=lambda season: f"/predict?season={season}",
    playoff=lambda season: f"/playoff?season={season}",
    conferences=lambda season: f"/conferences?season={season}",
)


def _rank_key(column: str):
    """Sort by a rank column; unranked teams go last instead of crashing."""
    return lambda row: (row[column] is None, row[column] or 0)


SORTS = {"predictive": _rank_key("rank"), "resume": _rank_key("resume_rank"),
         "offense": _rank_key("offense_rank"),
         "defense": _rank_key("defense_rank")}


def percent(value: float) -> str:
    """A whole-number percent that never overstates certainty.

    Plain rounding turns 0.3% into "0%" (reads as impossible) and 99.7%
    into "100%" (reads as certain). Anything strictly between shows as
    "<1%" / ">99%". Exact 0 and 100 -- a finished season, or a team
    mathematically in or out -- keep their plain form.
    """
    if 0 < value < 1:
        return "<1%"
    if 99 < value < 100:
        return ">99%"
    return f"{value:.0f}%"


# --- Team links: every team name on the site goes through these. -------

def team_link(team: str, season: int, urls: SiteUrls, size: str | None = "sm",
              lead: str = "") -> Markup:
    """A team's name, linked to its page for `season` -- or plain text if it
    wasn't FBS that season (FCS opponents have no page; no dead links).

    With a `size` the name comes as a chip: logo first, then `lead` (a
    rank like "#4", or "vs"/"at"), then the name. The logo slot is always
    there, so names line up whether or not a logo exists. `size=None` is
    the bare name, for running text where a logo would break the line."""
    if team in fbs_teams(season):
        name = Markup('<a href="{}" class="team-link">{}</a>').format(
            urls.team(team, season), team)
    else:
        name = escape(team)
    if size is None:
        return name
    lead_html = (Markup('<span class="team-lead">{}</span>').format(lead)
                 if lead else Markup(""))
    return Markup('<span class="team-chip">{}{}{}</span>').format(
        team_logo(team, size), lead_html, name)


@lru_cache(maxsize=None)
def _team_pattern(season: int) -> re.Pattern:
    # Longest first, so "North Texas" / "Texas A&M" win over "Texas".
    names = sorted(fbs_teams(season), key=len, reverse=True)
    return re.compile(r"(?<!\w)(" + "|".join(map(re.escape, names)) + r")(?!\w)")


def link_teams(text: str, season: int, urls: SiteUrls) -> Markup:
    """Escape free text ("Best game: W 35-10 vs Georgia") and link every
    FBS team named in it. Names only, no logos: this is running text."""
    parts, last = [], 0
    for match in _team_pattern(season).finditer(text):
        parts += [escape(text[last:match.start()]),
                  team_link(match.group(1), season, urls, size=None)]
        last = match.end()
    parts.append(escape(text[last:]))
    return Markup("").join(parts)


def logo_ids(names) -> dict[str, int]:
    """{team: CFBD logo id} for the pages whose JavaScript draws team names
    itself (Predict, Time Machine). Teams without a logo are left out."""
    return {n: i for n in names if (i := team_logo_id(n)) is not None}


def team_index(urls: SiteUrls) -> dict:
    """{team: {"c": latest conference, "l": logo id, "u": {season: page url}}}
    for every team that was ever FBS. Backs the header search and the team
    links in JS-rendered results; schedule-only, so it never fits a model."""
    index: dict[str, dict] = {}
    for season in available_seasons():          # oldest first: latest conf wins
        for team, conf in season_teams(season).items():
            entry = index.setdefault(
                team, {"c": conf, "l": team_logo_id(team), "u": {}})
            entry["c"] = conf or entry["c"]
            entry["u"][str(season)] = urls.team(team, season)
    return index


@lru_cache(maxsize=1)
def _data_through() -> str | None:
    """Date of the most recent completed game in the data.

    Drives the footer's "stats current through" line, so a reader can
    tell at a glance whether this week's games are in yet -- rather than
    quietly wondering why a team's record looks a day behind. Reads the
    latest season's completed games directly (cheap: just the CSV, no
    model fit), independent of get_season's rating pipeline. None only
    on a fresh checkout before the first data fetch has ever run.
    """
    latest = max(available_seasons())
    kickoffs = [g.kickoff for g in load_season(latest) if g.kickoff]
    if not kickoffs:
        return None
    latest_game = max(kickoffs)
    return f"{latest_game:%B} {latest_game.day}, {latest_game.year}"


@lru_cache(maxsize=1)
def _awaiting_scores() -> int:
    """Recent games with no final yet, for the "results are lagging" notice."""
    return awaiting_scores(load_remaining_schedule(max(available_seasons())),
                           datetime.now(timezone.utc))


@lru_cache(maxsize=1)
def _built_on() -> str:
    """The day this site was generated, for the footer."""
    today = datetime.now(timezone.utc)
    return f"{today:%B} {today.day}, {today.year}"


def base_context(active_tab: str, season: int, urls: SiteUrls = LIVE_URLS,
                 **extra) -> dict:
    """Context every template needs, plus the page's own `extra`."""
    return {
        "active_tab": active_tab,
        "season": season,
        "seasons": available_seasons(),
        "nav": urls.nav,
        "rank_url": urls.rank,
        "team_url": urls.team,
        "predict_url": urls.predict,
        "playoff_url": urls.playoff,
        "conferences_url": urls.conferences,
        "team_link": lambda team, s=season, size="sm", lead="": team_link(
            team, s, urls, size, lead),
        "link_teams": lambda text, s=season: link_teams(text, s, urls),
        "team_logo": team_logo,
        "percent": percent,
        "conference_logo": conference_logo,
        # Read by search.js so JS-drawn logos use the same CDN and sizes.
        "logo_config": logo_config(),
        "data_through": _data_through(),
        "awaiting_scores": _awaiting_scores(),
        "built_on": _built_on(),
        **extra,
    }


# --- Per-page context. `data` is an app.main.SeasonModel. ---------------

def rankings_context(data, sort: str) -> dict:
    return {
        "rankings": sorted(data.rankings, key=SORTS[sort]),
        "sort": sort,
        "model": data.model,
        "n_games": data.n_games,
        "max_week": data.max_week,
        "has_postseason": data.has_postseason,
    }


def conferences_context(data) -> dict:
    return {
        "conference_races": data.conference_races,
        "season_complete": not data.remaining,
        "spread": conference_spread(data.rankings),
        "n_teams": len(data.rankings),
    }


def conference_spread(rankings: list[dict]) -> list[dict]:
    """Box-plot stats of predictive rank for each conference, best average
    first. Rank: 1 = best, so "best" is the minimum rank. Independents
    (blank conference) aren't a conference and are left out."""
    by_conf: dict[str, list[int]] = {}
    for row in rankings:
        if row["conference"] and row["rank"]:
            by_conf.setdefault(row["conference"], []).append(row["rank"])
    spread = []
    for conf, ranks in by_conf.items():
        if len(ranks) < 2:          # quartiles need at least two teams
            continue
        q1, median, q3 = statistics.quantiles(ranks, n=4, method="inclusive")
        spread.append({"conference": conf, "teams": len(ranks),
                       "best": min(ranks), "q1": q1, "median": median,
                       "q3": q3, "worst": max(ranks),
                       "mean": statistics.fmean(ranks)})
    return sorted(spread, key=lambda s: (s["mean"], s["median"]))


def team_context(data, team: str) -> dict:
    row = next((r for r in data.rankings if r["team"] == team), None)
    return {
        "team": team,
        "row": row,
        "team_seasons": fbs_seasons(team),
        "form": team_form_context(data.form, team) if row else None,
        "path": (team_path(data, team, row["wins"], row["losses"])
                 if row else None),
        "game_log": (team_game_log(team, data.games, data.remaining,
                                   data.predictor) if row else []),
    }


def slate_context(data, record: dict | None = None) -> dict:
    """The next week's games (latest season only: it is the one with games
    left) and how the season's picks have done so far (`record`, from
    app.main.get_record; None when there are no lined games to grade)."""
    return {"slate": slate(data), "record": record_view(record)}


def predict_context(data) -> dict:
    teams = predict_teams(data)
    return {"teams": teams, "prediction": None,
            "logo_ids": logo_ids(t["name"] for t in teams)}


def time_machine_context(get_season) -> dict:
    """Every season's snapshot, for any-team-any-year matchups.

    `get_season` is passed in (app.main's cached fitter) rather than
    imported, so this module never imports app.main. Fits every season,
    so the first load on a fresh local server takes a few minutes.
    """
    snapshots, conference = {}, {}
    for season in available_seasons():
        data = get_season(season)
        label = (str(season) if not data.remaining
                 else f"{season} (through week {data.max_week})")
        snapshots[str(season)] = season_snapshot(data.rankings, data.predictor, label)
        conference.update({r["team"]: r["conference"] for r in data.rankings})
    return {
        "snapshots": snapshots,
        # Everyone who was ever FBS; latest conference wins.
        "teams": [{"name": t, "conference": c}
                  for t, c in sorted(conference.items())],
        "logo_ids": logo_ids(conference),
    }


# Teams outside the projected bracket still get a row if they make the
# field in at least this share of simulated seasons -- otherwise a team
# that's in 40% of the time would simply vanish from the page.
BUBBLE_MIN_PCT = 5.0


def bubble_teams(data) -> list[dict]:
    """Teams NOT on the projected bracket that still have real odds of
    making the field, most likely first."""
    odds = data.playoff_odds
    on_bracket = {t.team for t in data.playoff_field}
    conference = {r["team"]: r["conference"] for r in data.rankings}
    return [
        {"team": team, "conference": conference.get(team, ""),
         "made_field": pct, "auto_bid": odds.auto_bid[team],
         "won_it_all": odds.won_it_all[team]}
        for team, pct in sorted(odds.made_field.items(), key=lambda kv: -kv[1])
        if team not in on_bracket and pct >= BUBBLE_MIN_PCT
    ]


def playoff_context(data) -> dict:
    has_field = bool(data.playoff_field)
    snapshots = load_history(data.season)
    committee = ([t.team for t in data.playoff_field]      # seed order
                 if has_field and data.playoff_locked else [])
    return {
        "field": data.playoff_field,
        "odds": data.playoff_odds,
        # True: these are the committee's 12, so "odds of making it" are moot.
        "locked": data.playoff_locked,
        # Real results where games are played, the model's pick elsewhere.
        **_bracket_context(data, has_field),
        "bubble": bubble_teams(data) if has_field else [],
        "key_games": key_games(data) if has_field else [],
        "n_sims": n_sims(data),
        # How each team's odds of making the field moved week to week.
        "history_weeks": [s["week"] for s in snapshots],
        "history": odds_traces(snapshots, always_show=committee),
        # team -> seed for the committee's 12 (empty until the field is set)
        "seeds": {t.team: t.seed for t in data.playoff_field} if committee else {},
        "spark_size": (SPARK_WIDTH, SPARK_HEIGHT),
        # Nothing left to play: the bracket is a what-if on final ratings.
        "season_complete": not data.remaining,
    }


# --- Builders behind the contexts above. --------------------------------

def predict_teams(data) -> list[dict]:
    """Team picker entries for the predict page: name, rank, conference,
    record. Shared with the static export so the offline page can never
    quietly list a different set of teams than the live one."""
    rankings = {r["team"]: r for r in data.rankings}
    return [
        {"name": t, "rank": rankings[t]["rank"],
         "conference": rankings[t]["conference"],
         "record": f"{rankings[t]['wins']}-{rankings[t]['losses']}"}
        for t in sorted(data.model.fbs_ratings()) if t in rankings
    ]


def _log_entry(team: str, g, predictor, played: bool) -> dict:
    is_home = g.home_team == team
    prediction = predictor.predict(g.home_team, g.away_team, g.neutral_site)
    win_probability = (prediction.home_win_probability if is_home
                       else 1 - prediction.home_win_probability)
    entry = {
        "week": g.week,
        "opponent": g.away_team if is_home else g.home_team,
        "location": "neutral" if g.neutral_site else ("vs" if is_home else "at"),
        "played": played,
        "result": None,
        "win_probability": win_probability,
        "upset": None,
    }
    if played:
        scored, allowed = ((g.home_points, g.away_points) if is_home
                           else (g.away_points, g.home_points))
        won = scored > allowed
        entry["result"] = f"{'W' if won else 'L'} {scored}-{allowed}"
        entry["upset"] = won != (win_probability >= 0.5)
    return entry


def team_game_log(team: str, games: list, remaining: list, predictor) -> list[dict]:
    """One team's full schedule: played results plus upcoming predictions,
    in week order.

    The "model said" column for a PLAYED game is this exact predictor
    evaluated on that matchup -- not a separate backtest metric -- so a
    reader comparing it against the actual score is comparing the model
    to itself honestly, calibration warts included.
    """
    ratings = predictor.model.ratings
    entries = [_log_entry(team, g, predictor, played=True)
               for g in games if team in (g.home_team, g.away_team)]
    entries += [
        _log_entry(team, g, predictor, played=False)
        for g in remaining
        if team in (g.home_team, g.away_team)
        # same "no opinion, no guess" rule as simulate_remaining
        and g.home_team in ratings and g.away_team in ratings
    ]
    entries.sort(key=lambda e: e["week"])
    return entries


def _bracket_context(data, has_field: bool) -> dict:
    """The drawn bracket and the data its script needs.

    Real results only count against the committee's field: a simulated
    field is a what-if, so nothing in it has been played."""
    if not has_field:
        return {"bracket": None, "bracket_json": None}
    results = (cfp_results(data.playoff_field, data.games)
               if data.playoff_locked else {})
    bracket = build_bracket(data.playoff_field, data.playoff_odds,
                            data.predictor, results)
    model = win_model_payload(data.predictor, [t.team for t in data.playoff_field])
    return {"bracket": bracket,
            "bracket_json": bracket_data(bracket, data.playoff_field, model)}
