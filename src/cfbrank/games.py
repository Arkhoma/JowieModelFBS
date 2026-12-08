"""Load raw schedule CSVs into clean, typed game records.

One job: turn messy CSV rows into a `Game` list the model can trust.
Everything downstream assumes this module already handled the nulls,
the string/int coercion, and the FBS/FCS classification.

Design note -- FCS teams are NOT pooled. The mirror carries ~692
FCS-vs-FCS games per season across 129 FCS teams, so each one earns an
individual rating in the same regression. Beating Montana State (15-1)
and beating Campbell (3-9) are very different accomplishments, and the
graph is connected enough to prove it. See docs/MODEL_SPEC.md section 2.
"""

from __future__ import annotations

import csv
import gzip
import json
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path

# games.py lives at <root>/src/cfbrank/, so the project root is three up.
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_SCHEDULES = PROJECT_ROOT / "data" / "raw" / "schedules"

# The mirror's per-season schedule files omit the postseason before 2023.
# Two supplements fill the gap, tried in order for any season lacking it:
#   cfb_games_info.csv          mirror, bowls 2007-2020, no division column
#   <raw>/<season>/games.json.gz  CFBD API via tools/fetch_cfbd.py (any year)
GAMES_INFO_FILE = "cfb_games_info.csv"
POSTSEASON = "postseason"

NULLISH = {"", "NA", "NULL", "None"}

# Divisions we rate. 'ii' and 'iii' opponents are too weakly connected to
# the FBS graph to carry signal, and including them invites instability.
RATED_DIVISIONS = {"fbs", "fcs"}


@dataclass(frozen=True, slots=True)
class Game:
    """One completed game between two rated teams."""

    game_id: str
    season: int
    week: int
    season_type: str
    kickoff: datetime | None
    home_team: str
    away_team: str
    home_division: str
    away_division: str
    home_points: int
    away_points: int
    neutral_site: bool
    conference_game: bool
    home_conference: str
    away_conference: str
    notes: str = ""   # e.g. "CFP Semifinal at the Rose Bowl"; mostly blank
    @property
    def margin(self) -> int:
        """Positive means the home team won. Neutral-site still uses this sign."""
        return self.home_points - self.away_points

    @property
    def winner(self) -> str:
        return self.home_team if self.margin > 0 else self.away_team

    @property
    def loser(self) -> str:
        return self.away_team if self.margin > 0 else self.home_team

    @property
    def is_fbs_only(self) -> bool:
        return self.home_division == "fbs" and self.away_division == "fbs"

    @property
    def involves_fcs(self) -> bool:
        return "fcs" in (self.home_division, self.away_division)


def _blank(value: str | None) -> bool:
    return value is None or value.strip() in NULLISH


def _parse_bool(value: str | None) -> bool:
    return str(value).strip().upper() == "TRUE"


def _parse_kickoff(value: str | None) -> datetime | None:
    """CFBD emits ISO-8601 with a trailing Z. Return tz-aware UTC or None."""
    if _blank(value):
        return None
    text = value.strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _row_to_game(row: dict[str, str]) -> Game | None:
    """Convert one CSV row to a Game, or None if it is unusable.

    Returning None (rather than raising) is deliberate: the raw files
    contain D-II/D-III filler and future unplayed games, and those are
    expected absences, not errors.
    """
    if _blank(row.get("home_points")) or _blank(row.get("away_points")):
        return None  # not yet played

    home_division = (row.get("home_division") or "").strip().lower()
    away_division = (row.get("away_division") or "").strip().lower()
    if home_division not in RATED_DIVISIONS or away_division not in RATED_DIVISIONS:
        return None

    try:
        season = int(row["season"])
        week = int(row["week"])
        home_points = int(row["home_points"])
        away_points = int(row["away_points"])
    except (KeyError, ValueError):
        return None

    # A 0-0 "result" is not a tie -- overtime has made genuine 0-0 games
    # impossible since 1996. Upstream records cancelled/abandoned games
    # this way instead of leaving the score null. Observed 5 times across
    # 2022-2024, all FCS-vs-FCS. Letting these through would feed the
    # regression phantom games where neither team could score.
    if home_points == 0 and away_points == 0:
        return None

    return Game(
        game_id=row.get("game_id", ""),
        season=season,
        week=week,
        season_type=(row.get("season_type") or "regular").strip(),
        kickoff=_parse_kickoff(row.get("start_date")),
        home_team=row["home_team"].strip(),
        away_team=row["away_team"].strip(),
        home_division=home_division,
        away_division=away_division,
        home_points=home_points,
        away_points=away_points,
        neutral_site=_parse_bool(row.get("neutral_site")),
        conference_game=_parse_bool(row.get("conference_game")),
        home_conference=(row.get("home_conference") or "").strip(),
        away_conference=(row.get("away_conference") or "").strip(),
        notes=(row.get("notes") or "").strip(),
    )


@dataclass(frozen=True, slots=True)
class ScheduledGame:
    """One not-yet-played game -- for projections, not ratings.

    Deliberately score-free (a Game always has a final). Keeping this as
    a separate type means a projection can never accidentally be fed
    into code that expects a completed result.
    """

    season: int
    week: int
    kickoff: datetime | None
    home_team: str
    away_team: str
    home_division: str
    away_division: str
    neutral_site: bool
    conference_game: bool
    season_type: str = "regular"
    notes: str = ""    # e.g. "Pinstripe Bowl", "CFP First Round"; mostly blank

    @property
    def is_postseason(self) -> bool:
        return self.season_type == POSTSEASON


def _row_to_scheduled_game(row: dict[str, str]) -> ScheduledGame | None:
    """The mirror image of `_row_to_game`: keep only games with no score yet.

    Same division filter as rated games, so a projection never offers an
    opinion about a team the model doesn't rate.
    """
    if not (_blank(row.get("home_points")) or _blank(row.get("away_points"))):
        return None  # already played; load_season covers it

    home_team = (row.get("home_team") or "").strip()
    away_team = (row.get("away_team") or "").strip()
    if not home_team or not away_team:
        return None  # bowl slot not yet matched up ("TBD" vs "TBD")

    home_division = (row.get("home_division") or "").strip().lower()
    away_division = (row.get("away_division") or "").strip().lower()
    if home_division not in RATED_DIVISIONS or away_division not in RATED_DIVISIONS:
        return None

    try:
        season = int(row["season"])
        week = int(row["week"])
    except (KeyError, ValueError):
        return None

    return ScheduledGame(
        season=season,
        week=week,
        kickoff=_parse_kickoff(row.get("start_date")),
        home_team=home_team,
        away_team=away_team,
        home_division=home_division,
        away_division=away_division,
        neutral_site=_parse_bool(row.get("neutral_site")),
        conference_game=_parse_bool(row.get("conference_game")),
        season_type=(row.get("season_type") or "regular").strip(),
        notes=(row.get("notes") or "").strip(),
    )


def load_remaining_schedule(
    season: int, directory: Path = RAW_SCHEDULES
) -> list[ScheduledGame]:
    """This season's not-yet-played FBS/FCS games, for projections.

    Reads the same schedule file `load_season` does, keeping the
    opposite set of rows. Bowls that haven't been matched up yet
    ("TBD" vs "TBD") are dropped, same as any other unusable row.
    """
    rows = _read_season_rows(season, directory)
    games = [g for g in map(_row_to_scheduled_game, rows) if g is not None]
    games.sort(key=lambda g: (g.week, g.kickoff or datetime.max.replace(
        tzinfo=timezone.utc)))
    return games


# A game kicked off longer ago than this is over, whatever the feed says.
GAME_LENGTH = timedelta(hours=4)
# ...but only a RECENT one is "waiting on a score": an older unscored game
# (cancelled, forfeited) is settled, not lagging, and must not nag forever.
SCORE_LAG_WINDOW = timedelta(days=7)


def is_overdue(game: ScheduledGame, now: datetime) -> bool:
    """Kicked off long enough ago that it must be over, scored or not."""
    return game.kickoff is not None and game.kickoff <= now - GAME_LENGTH


def awaiting_scores(remaining: list[ScheduledGame], now: datetime) -> int:
    """How many games should be over by `now` but still have no final.

    That is the mirror lagging (see `_with_cfbd_scores`), not a game left
    to play, and the site says so rather than quietly showing a team's
    record a game behind.
    """
    return sum(1 for g in remaining
               if is_overdue(g, now) and g.kickoff >= now - SCORE_LAG_WINDOW)


def _read_rows(path: Path, encoding: str = "utf-8") -> list[dict[str, str]]:
    with path.open(encoding=encoding, newline="") as handle:
        return list(csv.DictReader(handle))


def _info_rows(season: int, directory: Path) -> list[dict[str, str]]:
    """Postseason rows from the mirror's games-info file (latin-1 encoded)."""
    path = directory / GAMES_INFO_FILE
    if not path.exists():
        return []
    return [r for r in _read_rows(path, encoding="latin-1")
            if r.get("season") == str(season)
            and r.get("season_type") == POSTSEASON]


def _cfbd_games(season: int, directory: Path) -> list[dict]:
    """A season's CFBD /games dump (see tools/fetch_cfbd.py), or []."""
    path = directory.parent / str(season) / "games.json.gz"
    if not path.exists():
        return []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def _cfbd_row(g: dict, season: int, season_type: str) -> dict[str, str]:
    """One CFBD /games entry, mapped to mirror columns."""
    return {
        "game_id": str(g.get("id", "")),
        "season": str(g.get("season", season)),
        "week": str(g.get("week", 1)),
        "season_type": season_type,
        "start_date": g.get("startDate") or "",
        "neutral_site": str(bool(g.get("neutralSite"))).upper(),
        "conference_game": str(bool(g.get("conferenceGame"))).upper(),
        "home_team": g.get("homeTeam") or "",
        "away_team": g.get("awayTeam") or "",
        "home_division": g.get("homeClassification") or "",
        "away_division": g.get("awayClassification") or "",
        "home_points": "" if g.get("homePoints") is None else str(g["homePoints"]),
        "away_points": "" if g.get("awayPoints") is None else str(g["awayPoints"]),
        "home_conference": g.get("homeConference") or "",
        "away_conference": g.get("awayConference") or "",
        "notes": g.get("notes") or "",
    }


def _cfbd_rows(season: int, directory: Path) -> list[dict[str, str]]:
    """Postseason rows from a CFBD /games dump, mapped to mirror columns."""
    return [_cfbd_row(g, season, POSTSEASON)
            for g in _cfbd_games(season, directory)
            if g.get("seasonType") == POSTSEASON]


def _with_cfbd_late_games(rows: list[dict[str, str]], season: int,
                          directory: Path) -> list[dict[str, str]]:
    """Add regular-season games CFBD lists and the mirror doesn't (yet).

    Conference championship games are only scheduled once the matchup is
    known, often the Saturday night before, and the mirror can be days
    behind. Without them This Week, the playoff odds and the Resume ranks
    are missing games that matter.

    Scope matches the mirror's: games with at least one FBS team. CFBD also
    lists hundreds of FCS-vs-FCS games the mirror leaves out on purpose;
    pulling those in would quietly change the ratings. A game is skipped if
    the mirror already has it (same id, or same teams that week) or if a
    team is still a placeholder. A running score is not a final.
    """
    have_ids = {r.get("game_id") for r in rows}
    have_matchups = {(r.get("week"), frozenset((r.get("home_team", "").strip(),
                                                r.get("away_team", "").strip())))
                     for r in rows}
    late = []
    for g in _cfbd_games(season, directory):
        row = _cfbd_row(g, season, g.get("seasonType") or "regular")
        divisions = {row["home_division"].lower(), row["away_division"].lower()}
        teams = (row["home_team"].strip(), row["away_team"].strip())
        if (g.get("seasonType") != "regular"
                or row["game_id"] in have_ids
                or "fbs" not in divisions or not divisions <= RATED_DIVISIONS
                or not all(teams) or "TBD" in teams
                or (row["week"], frozenset(teams)) in have_matchups):
            continue
        if not g.get("completed"):
            row["home_points"] = row["away_points"] = ""
        late.append(row)
    return rows + late


def _with_cfbd_scores(rows: list[dict[str, str]], season: int,
                      directory: Path) -> list[dict[str, str]]:
    """Fill scores the mirror hasn't published yet from the CFBD dump.

    The mirror lags: its last commit can land while Saturday's late games
    are still being played, and the next one may be a day or two away.
    Until it catches up those games would look unplayed (missing from the
    ratings, still "remaining" in the projections). CFBD publishes finals
    within hours, and the weekly build already downloads it, so a row with
    a blank score takes CFBD's final when CFBD says the game is over.

    Only blanks are filled; a score the mirror already has always wins.
    `completed` is required because CFBD reports running scores mid-game.
    """
    finals = {
        str(g["id"]): (g["homePoints"], g["awayPoints"])
        for g in _cfbd_games(season, directory)
        if g.get("completed")
        and g.get("homePoints") is not None and g.get("awayPoints") is not None
    }
    filled = []
    for row in rows:
        score = finals.get(row.get("game_id", ""))
        if score and (_blank(row.get("home_points")) or _blank(row.get("away_points"))):
            row = {**row, "home_points": str(score[0]), "away_points": str(score[1])}
        filled.append(row)
    return filled


def _read_season_rows(season: int, directory: Path) -> list[dict[str, str]]:
    """A season's schedule rows, newest results and late-posted games included.

    The one door both `load_season` (played games) and
    `load_remaining_schedule` (unplayed ones) go through, so a game can't be
    "played" to one and "remaining" to the other.
    """
    path = directory / f"schedules_{season}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"No schedule file for {season} at {path}. "
            "Run: python tools/fetch_mirror.py"
        )
    rows = _with_cfbd_scores(_read_rows(path), season, directory)
    return _with_cfbd_late_games(rows, season, directory)


def _with_divisions(rows: list[dict[str, str]],
                    divisions: dict[str, str]) -> list[dict[str, str]]:
    """Fill blank divisions from the season's regular-season games."""
    return [{**r,
             "home_division": r.get("home_division")
             or divisions.get(r["home_team"].strip(), ""),
             "away_division": r.get("away_division")
             or divisions.get(r["away_team"].strip(), "")}
            for r in rows]


def _renumber_postseason(games: list[Game]) -> list[Game]:
    """Put postseason games on the regular season's week axis, by date.

    Upstream labels every postseason game week 1, which sorts bowls and
    playoff games before the opener. Anything that splits by week (walk-
    forward backtests, "early season" measurements) then treats the
    season's final results as already known in September.

    A game that kicks off during a regular-season week gets that week
    (FCS playoffs start in late November). Later games get one week per 7
    days after the last regular week, so each playoff round is predicted
    from the rounds before it, and nothing sees a game played after it.
    """
    post = [g for g in games if g.season_type == POSTSEASON]
    regular = [g for g in games if g.season_type != POSTSEASON]
    starts = {}
    for g in regular:
        if g.kickoff is not None:
            starts[g.week] = min(starts.get(g.week, g.kickoff), g.kickoff)
    if not post or not starts:
        return games
    last_week = max(starts)
    after = starts[last_week] + timedelta(days=7)

    def week_of(game: Game) -> int:
        if game.kickoff is None:
            return last_week + 1
        if game.kickoff >= after:
            return last_week + 1 + (game.kickoff - after).days // 7
        return max(w for w, s in starts.items()
                   if s <= game.kickoff) if game.kickoff >= min(
                       starts.values()) else min(starts)

    return regular + [replace(g, week=week_of(g)) for g in post]


def load_season(season: int, directory: Path = RAW_SCHEDULES) -> list[Game]:
    """Load all completed, rated games for one season, postseason included."""
    rows = _read_season_rows(season, directory)
    if not any(r.get("season_type") == POSTSEASON for r in rows):
        seen = {r.get("game_id") for r in rows}
        supplement = _cfbd_rows(season, directory) or _info_rows(season, directory)
        divisions = {}
        for r in rows:
            divisions[r["home_team"].strip()] = (r.get("home_division") or "").strip().lower()
            divisions[r["away_team"].strip()] = (r.get("away_division") or "").strip().lower()
        rows += [r for r in _with_divisions(supplement, divisions)
                 if r.get("game_id") not in seen]
    games = [g for g in map(_row_to_game, rows) if g is not None]
    return _renumber_postseason(games)


def load_seasons(seasons, directory: Path = RAW_SCHEDULES) -> list[Game]:
    """Load several seasons at once, sorted chronologically."""
    collected: list[Game] = []
    for season in seasons:
        collected.extend(load_season(season, directory))
    collected.sort(key=lambda g: (g.season, g.week, g.kickoff or datetime.min.replace(
        tzinfo=timezone.utc)))
    return collected


# First season the model can rate: play-by-play (and so the efficiency
# half of the ensemble and the roster prior) starts in 2014. Older
# schedule files can exist on disk -- the mirror has them back to 2001 --
# and fitting them crashes with a singular matrix. That exact crash took
# down the first GitHub Pages build.
FIRST_SEASON = 2014


def available_seasons(directory: Path = RAW_SCHEDULES) -> list[int]:
    """Which ratable seasons (FIRST_SEASON onward) are on disk."""
    seasons = []
    for path in directory.glob("schedules_*.csv"):
        try:
            season = int(path.stem.split("_")[-1])
        except ValueError:
            continue
        if season >= FIRST_SEASON:
            seasons.append(season)
    return sorted(seasons)


def team_divisions(games: list[Game]) -> dict[str, str]:
    """Map team -> division. Last observation wins, so a team that moves up
    from FCS to FBS mid-dataset is recorded at its most recent level."""
    divisions: dict[str, str] = {}
    for game in games:
        divisions[game.home_team] = game.home_division
        divisions[game.away_team] = game.away_division
    return divisions


@lru_cache(maxsize=None)
def season_teams(season: int) -> dict[str, str]:
    """Every FBS team in one season -> its conference, from the schedule
    alone (no model fit, ~25 ms). Powers the site-wide team search and
    team links. Same team set the rankings table shows (tests check).
    Callers must not mutate the cached dict."""
    games = load_season(season)
    fbs = {t for t, d in team_divisions(games).items() if d == "fbs"}
    conference: dict[str, str] = {}
    for g in games:
        for team, conf in ((g.home_team, g.home_conference),
                           (g.away_team, g.away_conference)):
            if team in fbs and conf:
                conference.setdefault(team, conf)
    return {team: conference.get(team, "") for team in sorted(fbs)}


@lru_cache(maxsize=None)
def fbs_teams(season: int) -> frozenset[str]:
    """Every FBS team in one season."""
    return frozenset(season_teams(season))


def fbs_seasons(team: str) -> list[int]:
    """Seasons in which `team` played FBS, oldest first."""
    return [s for s in available_seasons() if team in fbs_teams(s)]
