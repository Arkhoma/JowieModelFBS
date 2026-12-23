// Win probability in the browser: the one copy of the math.
//
// Mirrors cfbrank.predict.Predictor (see static_export.py for why a
// calibrated rating per team plus the sorted historical errors is enough).
// predict.js and bracket.js both build their predictions on this, so the
// two pages can never disagree about a matchup.
//
//   const win = createWinModel(payload);   // {home_field, errors, calibrated}
//   win.margin(home, away, neutral)        // predicted home margin
//   win.winProbability(margin, neutral)    // from a margin
//   win.homeWinProbability(home, away, neutral)
function createWinModel(model) {
  // Index of the first sorted error that fails `keep` (binary search).
  function firstFailing(keep) {
    const errors = model.errors;
    let lo = 0, hi = errors.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (keep(errors[mid])) lo = mid + 1; else hi = mid;
    }
    return lo;
  }

  // Fraction of historical errors greater than -margin -- the same
  // empirical count cfbrank.predict._empirical_win_probability does.
  // Neutral site: averaged with the mirror image, as in
  // cfbrank.predict._neutral_win_probability, so swapping the two teams
  // gives the same answer.
  function winProbability(margin, neutral) {
    const n = model.errors.length;
    if (!n) return 0.5;
    const above = (n - firstFailing((e) => e <= -margin)) / n;  // e > -margin
    if (!neutral) return above;
    const below = firstFailing((e) => e < margin) / n;           // e < margin
    return (above + below) / 2;
  }

  function margin(home, away, neutral) {
    const homeField = neutral ? 0.0 : model.home_field;
    return (model.calibrated[home] - model.calibrated[away]) + homeField;
  }

  return {
    margin,
    winProbability,
    homeWinProbability: (home, away, neutral) =>
      winProbability(margin(home, away, neutral), neutral),
  };
}
