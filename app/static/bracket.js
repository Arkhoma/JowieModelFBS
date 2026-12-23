// Playoff bracket: let a visitor re-pick the games still to come.
//
// The page already holds every card, drawn in Python with our picks
// (templates/_bracket.html, cfbrank/bracket.py). This file never lays
// anything out. It works out who plays whom from the picks so far, prices
// each matchup with the shared win model (win_model.js), and fills in the
// hooks the template left: team chips, percentages, footers, the champion.
//
// Played games are never touched. Turning the mode off puts the original
// server-drawn cards back exactly as they were.
document.addEventListener("DOMContentLoaded", () => {
  const root = document.querySelector("[data-bracket]");
  if (!root) return;

  const data = JSON.parse(root.querySelector("[data-bracket-data]").textContent);
  const win = createWinModel(data.model);
  const games = data.games;                       // feeders before the games they feed
  if (games.every((g) => g.played)) return;       // nothing left to pick

  const byId = new Map(games.map((g) => [g.id, g]));
  const remaining = games.filter((g) => !g.played);
  const card = (g) => root.querySelector(`[data-game="${g.id}"]`);
  const chips = new Map([...root.querySelectorAll("[data-chip]")]
    .map((el) => [el.dataset.chip, el.firstElementChild]));

  const controls = root.querySelector("[data-bracket-controls]");
  const toggle = root.querySelector("[data-bracket-toggle]");
  const summary = root.querySelector("[data-bracket-summary]");
  const championBox = root.querySelector("[data-champion-name]").closest(".bracket-game");
  const championHeading = root.querySelector("[data-champion-heading]");
  const intro = root.querySelector("[data-bracket-intro]");

  // What to put back when the mode is switched off.
  const pristine = new Map([...remaining.map(card), championBox, championHeading]
    .map((el) => [el, el.innerHTML]));

  let picks = null;                               // game id -> team, while the mode is on

  const winnerOf = (id) => (byId.get(id).played ? byId.get(id).winner : picks[id]);
  const entrants = (g) => g.inputs.map(([kind, value]) => (kind === "team" ? value : winnerOf(value)));

  // The two sides, higher seed first (the higher seed hosts the round of 12),
  // and the chance the higher seed wins.
  function matchup(g) {
    const [top, bottom] = entrants(g).sort((a, b) => data.seeds[a] - data.seeds[b]);
    return { top, bottom, pTop: win.homeWinProbability(top, bottom, g.neutral) };
  }

  // A pick that is no longer possible (its team lost an earlier game the
  // visitor changed) falls back to the favorite, so the bracket stays whole.
  function settle() {
    for (const g of remaining) {
      const m = matchup(g);
      if (picks[g.id] !== m.top && picks[g.id] !== m.bottom) {
        picks[g.id] = m.pTop >= 0.5 ? m.top : m.bottom;
      }
    }
  }

  const pct = (p) => `${Math.round(p * 100)}%`;

  function odds(p) {
    if (p >= 0.1) return pct(p);
    return p >= 0.001 ? `${(p * 100).toFixed(1)}%` : "under 0.1%";
  }

  // A team's chip, without the link: the whole row is the button now.
  // The champion card shows the seed on its own line, so it drops the lead.
  function chipFor(team, { lead = true } = {}) {
    const chip = chips.get(team).cloneNode(true);
    for (const a of chip.querySelectorAll("a")) a.replaceWith(...a.childNodes);
    if (!lead) chip.querySelector(".team-lead")?.remove();
    return chip;
  }

  function footer(node, team, pWin) {
    const strong = document.createElement("strong");
    strong.textContent = team;
    if (Math.round(pWin * 100) === 50) node.replaceChildren("Your toss-up: ", strong, " by a hair");
    else node.replaceChildren("Your pick: ", strong, ` ${pct(pWin)}`);
  }

  function render() {
    let allHit = 1;
    for (const g of remaining) {
      const { top, bottom, pTop } = matchup(g);
      const picked = picks[g.id];
      const rows = card(g).querySelectorAll("[data-row]");
      [top, bottom].forEach((team, i) => {
        const row = rows[i];
        const p = i === 0 ? pTop : 1 - pTop;
        row.dataset.pickTeam = team;
        row.dataset.pickGame = g.id;
        row.setAttribute("role", "button");
        row.tabIndex = 0;
        row.setAttribute("aria-pressed", String(team === picked));
        row.classList.toggle("is-winner", team === picked);
        row.querySelector("[data-name]").replaceChildren(chipFor(team));
        const tail = row.querySelector("[data-tail]");
        tail.textContent = pct(p);
        tail.title = "Chance to win this game";
      });
      const pPicked = picked === top ? pTop : 1 - pTop;
      allHit *= pPicked;
      footer(card(g).querySelector("[data-pick-text]"), picked, pPicked);
    }

    const champ = winnerOf("final");
    championHeading.textContent = "Your champion";
    championBox.querySelector("[data-champion-name]").replaceChildren(chipFor(champ, { lead: false }));
    championBox.querySelector("[data-champion-note]").textContent = `#${data.seeds[champ]} seed`;
    summary.textContent = `Click a team to pick them; the rounds after update. Percentages are each `
      + `team's chance to win that game. Chance all ${remaining.length} of your picks come true: ${odds(allHit)}.`;
  }

  function pick(row) {
    picks[row.dataset.pickGame] = row.dataset.pickTeam;
    settle();
    render();
    // Re-rendering replaced the row's contents, not the row: focus stays put.
  }

  function start() {
    picks = Object.fromEntries(remaining.map((g) => [g.id, g.winner]));   // our picks
    root.classList.add("is-interactive");
    intro.hidden = true;                          // it explains our picks, not yours
    toggle.setAttribute("aria-pressed", "true");
    toggle.textContent = "Back to our picks";
    render();
  }

  function stop() {
    picks = null;
    root.classList.remove("is-interactive");
    intro.hidden = false;
    for (const [el, html] of pristine) el.innerHTML = html;
    toggle.setAttribute("aria-pressed", "false");
    toggle.textContent = "Make your own picks";
    summary.textContent = "";
  }

  toggle.addEventListener("click", () => (picks ? stop() : start()));

  root.addEventListener("click", (event) => {
    const row = picks && event.target.closest("[data-row][data-pick-game]");
    if (row) pick(row);
  });
  root.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" && event.key !== " ") return;
    const row = picks && event.target.closest("[data-row][data-pick-game]");
    if (!row) return;
    event.preventDefault();                       // Space would scroll the page
    pick(row);
  });

  controls.hidden = false;
});
