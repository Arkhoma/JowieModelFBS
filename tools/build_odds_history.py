"""Replay a season week by week and record each team's odds of making the
playoff field after every week.

    python tools/build_odds_history.py                  # latest season, week 3 on
    python tools/build_odds_history.py --season 2026 --from-week 3 --redo

Each week is a full refit (the same pipeline as the live site, via
app.main.build_season) fed only the games played by then, so it takes a few
minutes a week. It saves after every week and skips weeks already saved, so
it is safe to interrupt and rerun. Output: data/odds_history.json
(cfbrank.odds_history), committed so the published site needs no replay.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from app.main import build_season  # noqa: E402
from cfbrank.games import POSTSEASON, available_seasons, load_season  # noqa: E402
from cfbrank.odds_history import (  # noqa: E402
    load_history, save_history, season_as_of, snapshot,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--season", type=int, default=max(available_seasons()))
    parser.add_argument("--from-week", type=int, default=3,
                        help="first week to record (default 3: earlier odds are mostly the prior)")
    parser.add_argument("--redo", action="store_true", help="recompute weeks already saved")
    args = parser.parse_args()

    games = load_season(args.season)
    last_week = max(g.week for g in games if g.season_type != POSTSEASON)
    done = {s["week"]: s for s in load_history(args.season)}
    for week in range(args.from_week, last_week + 1):
        if week in done and not args.redo:
            print(f"week {week}: already saved")
            continue
        started = time.time()
        played, to_play = season_as_of(games, week)
        model = build_season(args.season, played, to_play, real_field=False)
        if model.playoff_odds is None:
            print(f"week {week}: too few ranked teams for a field, skipped")
            continue
        done[week] = snapshot(week, model.playoff_odds.made_field)
        save_history(args.season, list(done.values()))
        top = sorted(done[week]["made_field"].items(), key=lambda kv: -kv[1])[:5]
        print(f"week {week}: {len(to_play)} games left, {time.time() - started:.0f}s, top {top}",
              flush=True)


if __name__ == "__main__":
    main()
