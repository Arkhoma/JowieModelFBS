"""FastAPI app: rankings, predictions, backtest, and methodology.

Ratings are computed once at startup and cached -- the ridge solve takes
a couple of seconds and the underlying data only changes weekly.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from cfbrank.cfp_field import load_cfp_field  # noqa: E402
from cfbrank.ensemble import EFFICIENCY_METRIC, EnsembleModel  # noqa: E402
from cfbrank.form import season_form  # noqa: E402
from cfbrank.bracket import cfp_results, winners_only  # noqa: E402
from cfbrank.epa_ridge import (  # noqa: E402
    build_epa_games, fit_epa_ratings_primed, get_ep_model,
)
from cfbrank.games import (  # noqa: E402
    POSTSEASON, available_seasons, load_remaining_schedule, load_season,
)
from cfbrank.lines import home_lines, total_lines  # noqa: E402
from cfbrank.offdef_prior import fit_points_model  # noqa: E402
from cfbrank.explain import explain_rankings  # noqa: E402
from cfbrank.playoff import (  # noqa: E402
    consensus_field, simulate_bracket, simulate_fields,
)
from cfbrank.predict import Predictor  # noqa: E402
from cfbrank.prior import home_field_prior  # noqa: E402
from cfbrank.prior_model import build_roster_prior_or_empty  # noqa: E402
from cfbrank.projection import (  # noqa: E402
    project_all, project_conference_races, simulate_conference_champions,
    simulate_remaining,
)
from cfbrank.resume import (  # noqa: E402
    build_resumes, rank_resumes, simulate_resume_ranks,
)
from cfbrank.ridge import fit  # noqa: E402
from cfbrank.scenarios import PlayoffScenarios  # noqa: E402
from cfbrank.season_record import walk_season, weekly_record  # noqa: E402
from cfbrank.scorecard import load_scorecard  # noqa: E402
from cfbrank.vegas_script import (  # noqa: E402
    VegasScript, alerts_active, fit_market_ratings,
)

from app.pages import (  # noqa: E402
    LIVE_URLS, SORTS, base_context, conferences_context, playoff_context,
    predict_context, rankings_context, slate_context, team_context, team_index,
    time_machine_context,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEMPLATES = Jinja2Templates(directory=str(PROJECT_ROOT / "app" / "templates"))

# Cross-validated on 2024: lambda=5, scale=28, no recency decay.
# See docs/MODEL_SPEC.md -- these were measured, not chosen.
FITTED_PARAMS = {"lambda_": 5.0, "margin_scale": 28.0, "halflife": 1e6}

# Written by tools/benchmark_vs_market.py: walk-forward PRODUCTION
# predictions next to the closing line. Rerun it after any model change.
BENCHMARK_PATH = PROJECT_ROOT / "data" / "benchmark_vs_market.csv"

app = FastAPI(title="JowieModel FBS")
app.mount("/static", StaticFiles(directory=str(PROJECT_ROOT / "app" / "static")),
          name="static")


@dataclass(slots=True)
class SeasonModel:
    """Everything the UI needs for one season."""

    season: int
    model: object
    predictor: Predictor
    rankings: list[dict]
    n_games: int
    max_week: int
    has_postseason: bool = False
    uses_epa: bool = False
    conference_races: dict[str, list[tuple[str, float]]] = None
    games: list = None
    remaining: list = None
    playoff_field: list = None
    playoff_odds: object = None
    form: object = None          # cfbrank.form.SeasonForm, or None (pre-2018)
    scenarios: object = None     # cfbrank.scenarios.PlayoffScenarios, or None
    playoff_locked: bool = False  # True: the field is the committee's, not simulated

def _build_epa_model(season: int, games, margin_prior):
    """Efficiency ratings for one season, or None if unavailable.

    Play data does not cover every season, and a missing parquet file is
    an expected absence rather than an error -- the margin model alone
    still produces a perfectly good ranking.

    Shares the margin model's preseason prior (translated into EPA
    units) rather than shrinking toward zero. Without it, three games of
    blowouts over weak opponents can out-rate a real contender -- see
    epa_ridge.fit_epa_ratings_primed for the New Mexico case that found
    this.
    """
    try:
        epa_games = build_epa_games(season, games, get_ep_model(),
                                    metric=EFFICIENCY_METRIC)
    except (FileNotFoundError, ValueError, KeyError):
        return None
    if len(epa_games) < 50:
        return None
    try:
        return fit_epa_ratings_primed(epa_games, margin_prior)
    except (ValueError, np.linalg.LinAlgError):
        return None


@lru_cache(maxsize=4)
def get_record(season: int) -> dict | None:
    """How this season's picks have done: each week's games predicted from
    earlier weeks only, graded against the closing line (cfbrank.season_record).

    Separate from get_season on purpose. It refits the model once per week,
    so adding it to every season's fit would slow the Time Machine's
    all-seasons load for a number only the This Week page shows.
    None when there are no games to grade, or no play data for the season.
    """
    try:
        return weekly_record(walk_season(
            season, home_lines(), total_lines(), include_unlined=True))
    except (FileNotFoundError, ValueError, KeyError):
        return None


@lru_cache(maxsize=16)
def get_season(season: int) -> SeasonModel:
    """Fit and cache the rating model for one season."""
    return build_season(season, load_season(season),
                        load_remaining_schedule(season))


def build_season(season: int, games, remaining, *,
                 real_field: bool = True) -> SeasonModel:
    """Fit one season from `games` (played) and `remaining` (still to play).

    get_season passes everything the data holds. tools/build_odds_history.py
    passes the season as it stood after an earlier week, with
    `real_field=False` so those weeks aren't overwritten by the committee's
    picks (cfbrank.cfp_field), which didn't exist yet.
    """
    # Shrink toward a roster-aware preseason estimate rather than league
    # average: last three seasons plus returning production and portal
    # moves (cfbrank.prior_model). Without a prior, week-3 ratings are
    # noise -- 260 games across 228 teams once had Mississippi State #1.
    prior = build_roster_prior_or_empty(season)
    margin_model = fit(games, prior=prior or None,
                       home_field_prior=home_field_prior(season),
                       **FITTED_PARAMS)

    # Stack per-play success rate on top of scoring margin. Each carries
    # signal the other lacks; see cfbrank.ensemble for the measurements.
    epa_model = _build_epa_model(season, games, prior or None)
    model = (EnsembleModel(margin_model, epa_model) if epa_model is not None
             else margin_model)

    # Offense and defense in points. Used for DISPLAY and for predicted
    # totals only -- it did not improve spreads (the split priors bought
    # -0.002 pts/game over the control), so it stays out of the ranking.
    offdef_model = fit_points_model(season, games, home_field_prior(season))

    predictor = Predictor.from_model(model, games, total_model=offdef_model,
                                     vegas=_vegas_script(games))

    # Two ratings, never averaged. Predictive answers "who is best";
    # resume answers "who has earned the most." They genuinely disagree,
    # and forcing them into one number is the exact incoherence this
    # project exists to avoid. See docs/MODEL_SPEC.md.
    resumes = build_resumes(games, model, predictor.errors)
    resume_rank = {r.team: rank for rank, r in rank_resumes(resumes, model)}

    records = _compute_records(games)
    ranked = sorted(model.fbs_ratings().items(), key=lambda kv: -kv[1])
    off_rank = _rank_fbs(offdef_model, offdef_model.offense_rating)
    def_rank = _rank_fbs(offdef_model, offdef_model.defense_rating)

    # FCS teams are rated (see cfbrank.games for why) but never shown --
    # the rankings table, Predict page and resume board all filter down
    # to FBS alone, so the conference map does too. Without this filter,
    # an FBS team's handful of FCS opponents pulled whole FCS conferences
    # (Big Sky, Ivy League, ...) into the Conference Races section.
    #
    # "FBS Independents" is dropped too -- it isn't a real conference, its
    # members never play a "conference game" by definition, so every team
    # in it would sit at a permanent, meaningless 3-way tie that never
    # updates with results. A playoff auto-bid for "winning" that would be
    # nonsense, not a projection.
    conference_of = {
        team: conf for team, conf in _conference_map(games).items()
        if model.divisions.get(team) == "fbs" and "independent" not in conf.lower()
    }

    # Rest-of-season outlook: one shared Monte Carlo draw feeds both the
    # per-team projected record and the conference-race odds, so they
    # can't quietly disagree about how a shared game turned out.
    # Seasons with nothing left to play (remaining == []) still work --
    # every team just projects to its final record with 0 games left.
    sim = simulate_remaining(remaining, predictor)
    projections = project_all([team for team, _ in ranked], records, sim)
    conference_races = project_conference_races(conference_of, games, sim)

    # Playoff field: seeded from Resume rank (not Predictive -- see
    # cfbrank.playoff for why). The field is rebuilt for EVERY simulated
    # season from that season's own conference champions and its own
    # final resume ranking (same shared draw as the races above), not
    # once from each conference's likeliest finisher -- a diffuse race
    # like the SEC's would otherwise be represented by one team that
    # usually isn't the one who wins it.
    committee_field = (load_cfp_field(season, resume_rank, conference_of)
                       if real_field else None)
    playoff_field, playoff_odds, scenarios = _playoff_projection(
        games, sim, resumes, model, predictor, resume_rank, conference_of,
        committee_field)

    rankings = []
    for rank, (team, rating) in enumerate(ranked, 1):
        wins, losses = records.get(team, (0, 0))
        resume = resumes.get(team)
        projection = projections.get(team)
        rankings.append({
            "rank": rank,
            "team": team,
            "rating": rating,
            "wins": wins,
            "losses": losses,
            "conference": conference_of.get(team, ""),
            "sos": _strength_of_schedule(games, team, model),
            "resume_rank": resume_rank.get(team),
            "resume_score": resume.score if resume else None,
            "best_win": _describe(resume.best_win) if resume else None,
            "worst_loss": _describe(resume.worst_loss) if resume else None,
            "offense": offdef_model.offense_rating(team),
            "defense": offdef_model.defense_rating(team),
            "offense_rank": off_rank.get(team),
            "defense_rank": def_rank.get(team),
            "projection": projection,
        })

    # "Why #N" lines for the team page, from numbers already fitted above.
    why = explain_rankings(rankings, model, prior, games, predictor)
    for row in rankings:
        row["why"] = why[row["team"]]

    return SeasonModel(
        season=season,
        model=model,
        predictor=predictor,
        rankings=rankings,
        n_games=len(games),
        max_week=max(g.week for g in games),
        has_postseason=any(g.season_type == POSTSEASON for g in games),
        conference_races=conference_races,
        uses_epa=epa_model is not None,
        games=games,
        remaining=remaining,
        playoff_field=playoff_field,
        playoff_odds=playoff_odds,
        scenarios=scenarios,
        playoff_locked=committee_field is not None,
        form=season_form(season),
    )


def _playoff_projection(games, sim, resumes, model, predictor, resume_rank,
                        conference_of, committee_field):
    """(field, bracket odds, scenarios) -- or Nones for a season too thin
    to field 12 teams.

    Once the committee has picked (`committee_field`), nothing is left to
    simulate about WHO is in: the bracket odds are played out from that one
    field, and there are no scenarios (every "does this game change who
    makes it" answer is no). The pages read `scenarios is None` as "don't
    show odds of making the field".
    """
    if committee_field is not None:
        played = winners_only(cfp_results(committee_field, games))
        return (committee_field,
                simulate_bracket([committee_field] * sim.n_sims, predictor,
                                 results=played), None)
    champions = simulate_conference_champions(conference_of, games, sim)
    ranked_teams, simulated_ranks = simulate_resume_ranks(
        resumes, model, predictor.errors, sim)
    try:
        fields = simulate_fields(ranked_teams, simulated_ranks,
                                 conference_of, champions)
        odds = simulate_bracket(fields, predictor)
        # "What if" questions are filters over these same simulated seasons.
        return (consensus_field(odds, resume_rank, conference_of), odds,
                PlayoffScenarios.from_fields(sim, fields))
    except ValueError:
        # Too few ranked conferences/teams for a 12-team field (a thin
        # fixture season, say) -- no playoff page rather than a broken one.
        return None, None, None


def _vegas_script(games) -> VegasScript | None:
    """The Predict page's second number. Never touches the rankings."""
    market = fit_market_ratings(games, home_lines())
    return (VegasScript(market, alerts_on=alerts_active(games))
            if market is not None else None)


def _rank_fbs(model, score) -> dict[str, int]:
    """1 = best FBS team by `score` (both sides read bigger-is-better)."""
    fbs = [t for t in model.teams if model.divisions.get(t) == "fbs"]
    return {team: i for i, team in enumerate(
        sorted(fbs, key=score, reverse=True), 1)}


def _describe(game) -> str | None:
    """Short label for a marquee win or a bad loss."""
    if game is None:
        return None
    return f"{game.opponent} ({game.win_probability:.0%})"


def _compute_records(games) -> dict[str, tuple[int, int]]:
    records: dict[str, list[int]] = {}
    for game in games:
        for team in (game.home_team, game.away_team):
            records.setdefault(team, [0, 0])
        records[game.winner][0] += 1
        records[game.loser][1] += 1
    return {team: (w, l) for team, (w, l) in records.items()}


def _conference_map(games) -> dict[str, str]:
    """team -> conference, built in one pass over the season's games.

    Replaces a team-by-team scan (one full pass over every game, per
    team) that got expensive once conference-race odds needed the same
    mapping for every FBS team at once.
    """
    conference_of: dict[str, str] = {}
    for game in games:
        if game.home_conference:
            conference_of.setdefault(game.home_team, game.home_conference)
        if game.away_conference:
            conference_of.setdefault(game.away_team, game.away_conference)
    return conference_of


def _strength_of_schedule(games, team: str, model) -> float:
    """Average rating of every opponent faced."""
    opponents = [
        game.away_team if game.home_team == team else game.home_team
        for game in games
        if team in (game.home_team, game.away_team)
    ]
    if not opponents:
        return 0.0
    return sum(model.rating(o) for o in opponents) / len(opponents)


def _latest_season() -> int:
    seasons = available_seasons()
    if not seasons:
        raise RuntimeError("No schedule data. Run tools/fetch_mirror.py")
    return max(seasons)


def _season(season: int | None) -> int:
    """The requested season, or the latest. 404 for one we can't rate --
    `?season=1999` used to crash the fit with a 500."""
    if season is None:
        return _latest_season()
    if season not in available_seasons():
        raise HTTPException(404, f"No {season} season. Try one of "
                                 f"{available_seasons()[0]}-{_latest_season()}.")
    return season


@app.get("/", response_class=HTMLResponse)
def rankings_page(
    request: Request,
    season: int | None = None,
    sort: str = "predictive",
):
    """The rankings table, sortable by either rating.

    Sorting re-orders one table rather than serving two pages, so the
    other rating always stays visible next to it. Seeing the disagreement
    is the point.
    """
    season = _season(season)
    sort = sort if sort in SORTS else "predictive"
    return TEMPLATES.TemplateResponse(request, "rankings.html", base_context(
        "rankings", season, **rankings_context(get_season(season), sort)))


@app.get("/team/{team_name}", response_class=HTMLResponse)
def team_page(request: Request, team_name: str, season: int | None = None):
    """One team's card: record, projection, why it ranks there, game log.

    `team_name` comes in URL-decoded by FastAPI already, so this matches
    directly against the rankings dict built from the same team names.
    """
    season = _season(season)
    return TEMPLATES.TemplateResponse(request, "team.html", base_context(
        "rankings", season, **team_context(get_season(season), team_name)))


@app.get("/playoff", response_class=HTMLResponse)
def playoff_page(request: Request, season: int | None = None):
    """Projected 12-team CFP field, seeded, with per-team bracket odds.

    None when the season is too thin for a 12-team field (get_season
    already tried and gave up) -- the template shows a plain message
    instead of a broken bracket.
    """
    season = _season(season)
    return TEMPLATES.TemplateResponse(request, "playoff.html", base_context(
        "playoff", season, **playoff_context(get_season(season))))


@app.get("/conferences", response_class=HTMLResponse)
def conferences_page(request: Request, season: int | None = None):
    """Conference races: odds of the best conference record, per league."""
    season = _season(season)
    return TEMPLATES.TemplateResponse(request, "conferences.html", base_context(
        "conferences", season, **conferences_context(get_season(season))))


@app.get("/search-index.json")
def search_index():
    """Every team-season page, for the header search. Schedule-only: no
    model fit, so it's instant even on a cold server."""
    return JSONResponse(team_index(LIVE_URLS))


@app.get("/predict", response_class=HTMLResponse)
def predict_page(request: Request, season: int | None = None):
    season = _season(season)
    return TEMPLATES.TemplateResponse(request, "predict.html", base_context(
        "predict", season, **predict_context(get_season(season))))


@app.get("/slate", response_class=HTMLResponse)
def slate_page(request: Request):
    """The next week's games: our pick, the market's, and how much each one
    moves the playoff odds. Latest season only -- it's the one with games
    left to play."""
    season = _latest_season()
    return TEMPLATES.TemplateResponse(request, "slate.html", base_context(
        "slate", season,
        **slate_context(get_season(season), get_record(season))))


@app.get("/time-machine", response_class=HTMLResponse)
def time_machine_page(request: Request):
    """Any team from any season vs any other. Runs in the browser from
    embedded per-season snapshots -- see cfbrank.time_machine."""
    return TEMPLATES.TemplateResponse(request, "time_machine.html", base_context(
        "predict", _latest_season(), **time_machine_context(get_season)))


@app.post("/predict", response_class=HTMLResponse)
def run_prediction(
    request: Request,
    home_team: str = Form(...),
    away_team: str = Form(...),
    season: int = Form(...),
    neutral_site: str = Form("off"),
):
    data = get_season(_season(season))
    is_neutral = neutral_site == "on"
    home_team, away_team = home_team.strip(), away_team.strip()

    def result(**extra):
        return TEMPLATES.TemplateResponse(request, "_prediction_result.html",
                                          base_context("predict", season, **extra))

    # The pickers are free-text search boxes now, so a typo can reach us.
    known = data.model.fbs_ratings()
    unknown = [t for t in (away_team, home_team) if t not in known]
    if unknown:
        return result(error=f"Unknown team: {', '.join(unknown)}. "
                            "Pick one from the list.", prediction=None)
    if home_team == away_team:
        return result(error="A team cannot play itself. Pick two different teams.",
                      prediction=None)
    return result(prediction=data.predictor.predict(home_team, away_team, is_neutral),
                  error=None)


@app.get("/about", response_class=HTMLResponse)
def about_page(request: Request):
    """Accuracy and methodology, on one page.

    Accuracy is graded from the saved production benchmark rather than
    recomputed here. The old tab re-ran a margin-only backtest on every
    load, which was slow and, worse, graded a model the site no longer
    served once the ensemble shipped.
    """
    season = _latest_season()
    return TEMPLATES.TemplateResponse(request, "about.html", base_context(
        "about", season,
        model=get_season(season).model,
        card=load_scorecard(BENCHMARK_PATH),
    ))


@app.get("/accuracy")
@app.get("/method")
def legacy_about():
    """Old tab URLs, kept alive for bookmarks."""
    return RedirectResponse("/about", status_code=301)


@app.get("/health")
def health():
    return {"status": "ok", "seasons": available_seasons()}
