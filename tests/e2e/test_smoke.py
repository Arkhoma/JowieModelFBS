"""Browser smoke tests: the pages load clean and the interactive bits work.

Everything here is something the Python tests can't see, because it only
happens in a browser: JavaScript errors, the combobox filter, logos drawn
by JS, layout overflow. (The team-picker filter once reordered options
without hiding any; no Python test could have caught that.)

See conftest.py for how to run them.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Playwright is a test-only dependency: without it these skip, not break collection.
expect = pytest.importorskip("playwright.sync_api").expect

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from build_static_site import STATIC_URLS, _latest  # noqa: E402

pytestmark = pytest.mark.e2e

LATEST = _latest()
PAGES = {
    "home": "index.html",
    "rankings": STATIC_URLS.rank(LATEST, "predictive"),
    "conferences": STATIC_URLS.conferences(LATEST),
    "playoff": STATIC_URLS.playoff(LATEST),
    "predict": STATIC_URLS.predict(LATEST),
    "this week": STATIC_URLS.nav["slate"],
    "time machine": STATIC_URLS.nav["time_machine"],
    "about": STATIC_URLS.nav["about"],
}


@pytest.mark.parametrize("path", PAGES.values(), ids=PAGES.keys())
def test_page_loads_clean(browser_page, path):
    browser_page.open(path)
    page = browser_page.page
    expect(page.locator("main h1, main h2").first).to_be_visible()
    expect(page.locator("nav[aria-label=Main] a")).to_have_count(6)
    assert browser_page.problems == []


@pytest.mark.parametrize("width", [390, 1280], ids=["phone", "desktop"])
def test_nav_fits_without_sideways_scrolling(browser_page, width):
    page = browser_page.page
    page.set_viewport_size({"width": width, "height": 800})
    browser_page.open(PAGES["rankings"])
    expect(page.locator("nav[aria-label=Main] a").last).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")


def test_header_search_shows_logos_and_texas_is_upside_down(browser_page):
    browser_page.open(PAGES["home"])
    page = browser_page.page
    search = page.locator("#site-search")
    search.click()
    search.press_sequentially("texas", delay=40)
    options = page.locator("#site-search-list [role=option]")
    expect(options.first).to_be_visible()
    texas = options.filter(has_text="Texas").first
    assert "logo-flipped" in (texas.locator("img").get_attribute("class") or "")
    other = options.filter(has_text="Texas A&M")
    if other.count():
        assert "logo-flipped" not in (other.locator("img").get_attribute("class") or "")


def test_picker_filters_for_real_and_shows_the_chosen_teams_logo(browser_page):
    browser_page.open(PAGES["predict"])
    page = browser_page.page
    away = page.locator("#away_team")
    field_logo = away.locator("xpath=../span[@data-combo-logo]//img")

    away.click()
    away.press("Control+A")
    away.press_sequentially("ala", delay=40)       # real key presses, not .value =
    names = page.locator("#away_team-list [role=option]:visible").evaluate_all(
        "els => els.map(e => e.dataset.value)")
    assert names and all("ala" in n.lower() for n in names)
    assert "Air Force" not in names                # hidden, not just reordered
    expect(field_logo).to_have_count(0)            # partial text: empty slot

    away.press_sequentially("bama", delay=40)      # now exactly "Alabama"
    expect(field_logo).to_have_count(1)
    assert browser_page.problems == []


def test_predict_shows_a_scoreboard_with_logos_but_none_in_the_sentences(browser_page):
    browser_page.open(PAGES["predict"])
    page = browser_page.page
    page.get_by_role("button", name="Predict").click()
    board = page.locator("#result .scoreboard")
    expect(board).to_be_visible()
    expect(board.locator(".logo-md")).to_have_count(2)
    expect(board.locator(".text-center .logo-slot")).to_have_count(0)  # "At ..." / "by" lines
    # Default matchup is Texas at Oklahoma: Texas is upside down on the board
    # and in its win-probability row.
    expect(page.locator("#result img.logo-flipped")).to_have_count(2)
    assert browser_page.problems == []


def test_swap_moves_the_names_and_their_logos(browser_page):
    browser_page.open(PAGES["predict"])
    page = browser_page.page
    home_logo = page.locator("#home_team").locator("xpath=../span[@data-combo-logo]//img")
    page.locator("#swap-teams").click()
    expect(page.locator("#away_team")).to_have_value("Oklahoma")
    expect(page.locator("#home_team")).to_have_value("Texas")
    assert "logo-flipped" in (home_logo.get_attribute("class") or "")   # Texas is home now


def test_time_machine_runs_a_matchup(browser_page):
    browser_page.open(PAGES["time machine"])
    page = browser_page.page
    page.get_by_role("button", name="Run it").click()
    board = page.locator("#result .scoreboard")
    expect(board).to_be_visible()
    expect(board.locator(".text-center .logo-slot")).to_have_count(0)
    assert browser_page.problems == []


def test_this_week_sorts_by_each_button_or_says_no_games_are_left(browser_page):
    """Games come in kickoff order; each button re-orders them to the
    positions Python worked out (data-order-<sort>), and the impact sort
    puts the biggest playoff swing first while the field is still open."""
    browser_page.open(PAGES["this week"])
    page = browser_page.page
    rows = page.locator("[data-sortable] > tr")      # not the season-record table below
    if rows.count() == 0:
        expect(page.get_by_text("No games left to predict")).to_be_visible()
        return
    buttons = page.locator("[data-sort-buttons] button")
    expect(buttons.first).to_be_visible()                 # the script un-hid them
    expect(buttons.first).to_have_attribute("aria-pressed", "true")
    for key in buttons.evaluate_all("els => els.map(e => e.dataset.sort)")[::-1]:
        page.locator(f"[data-sort-buttons] button[data-sort={key}]").click()
        expect(page.locator(f"button[data-sort={key}]")).to_have_attribute("aria-pressed", "true")
        order = rows.evaluate_all(f"els => els.map(e => Number(e.dataset.order{key.title()}))")
        assert order == list(range(len(order)))
        if key == "impact":
            widths = page.locator("[data-sortable] > tr .bg-brick").evaluate_all(
                "els => els.map(e => parseFloat(e.style.width))")
            assert widths == sorted(widths, reverse=True)
    assert page.locator("[data-sort-buttons] [aria-pressed=true]").count() == 1
    assert browser_page.problems == []


def test_this_week_on_a_phone_fits_without_sideways_scrolling(browser_page):
    """The impact column once sat off-screen on phones. Now each game's cell
    carries it, and exactly one copy of the bar is visible per game. Once
    the CFP field is set there is no impact to show, so no bar at all."""
    page = browser_page.page
    page.set_viewport_size({"width": 390, "height": 800})
    browser_page.open(PAGES["this week"])
    first = page.locator(".stat-table tbody tr").first
    if first.count() == 0:
        pytest.skip("no games this week")
    has_impact = page.locator(".impact-cell").count() > 0   # in the page, even if hidden
    expect(first.locator(".bg-brick:visible")).to_have_count(1 if has_impact else 0)
    assert page.evaluate("""() => {
        const wrap = document.querySelector('.stat-table').parentElement;
        return wrap.scrollWidth <= wrap.clientWidth + 1;
    }""")


@pytest.mark.parametrize("width", [360, 390], ids=["small-phone", "phone"])
def test_playoff_tables_fit_a_phone_once_the_field_is_set(browser_page, width):
    """The title-odds and result columns once sat off-screen on phones.
    Before selection the odds table has nine columns and scrolls on purpose,
    so this only applies to the committee's four-column bracket."""
    page = browser_page.page
    page.set_viewport_size({"width": width, "height": 800})
    browser_page.open(PAGES["playoff"])
    if page.get_by_text("First-Round Byes").count() == 0:
        pytest.skip("the CFP field isn't set yet")
    overflowing = page.locator(".stat-table").evaluate_all("""tables => tables
        .map(t => t.parentElement)
        .filter(w => w.scrollWidth > w.clientWidth + 1)
        .length""")
    assert overflowing == 0
    assert browser_page.problems == []


@pytest.mark.parametrize("width", [360, 1280], ids=["small-phone", "desktop"])
def test_the_playoff_bracket_is_drawn_and_fits(browser_page, width):
    """Twelve teams make 4 + 4 + 2 + 1 games, two teams in each, and the
    tree fits the screen without sideways scrolling (stacked on phones)."""
    page = browser_page.page
    page.set_viewport_size({"width": width, "height": 900})
    browser_page.open(PAGES["playoff"])
    bracket = page.locator("section[aria-labelledby=bracket-title]")
    expect(bracket).to_be_visible()
    rounds = bracket.locator(".bracket-round:not(.bracket-champion)")
    assert rounds.evaluate_all("els => els.map(e => e.querySelectorAll('.bracket-game').length)") \
        == [4, 4, 2, 1]
    assert bracket.locator(".bracket-game:not(.stat-accent) .bracket-team").count() == 22
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    assert browser_page.problems == []


def _picks_text(bracket):
    """Each projected game's footer, with the wording of the mode stripped:
    the team and the percentage are what must not change."""
    texts = bracket.locator("[data-pick-text]").all_inner_texts()
    return [" ".join(t.replace("Your ", "").replace("Pick", "pick").split()).lower()
            .replace("pick: ", "").replace("toss-up: ", "") for t in texts]


def test_your_own_bracket_starts_from_our_picks_and_prices_the_same(browser_page):
    """The browser prices games with win_model.js, the server with Python.
    Before a single click the two must agree on every game, or the numbers
    on the page would change the moment someone pressed the button."""
    page = browser_page.page
    browser_page.open(PAGES["playoff"])
    bracket = page.locator("section[aria-labelledby=bracket-title]")
    toggle = bracket.locator("[data-bracket-toggle]")
    if toggle.count() == 0 or not toggle.is_visible():
        pytest.skip("no games left to pick")
    before = _picks_text(bracket)
    assert before, "expected at least one projected game"

    toggle.click()
    expect(toggle).to_have_attribute("aria-pressed", "true")
    assert _picks_text(bracket) == before
    expect(bracket.locator("[data-bracket-summary]")).to_contain_text("Chance all")
    # The intro describes OUR picks and what the percentages meant there.
    expect(bracket.locator("[data-bracket-intro]")).to_be_hidden()

    toggle.click()                                   # back to the server's drawing
    expect(toggle).to_have_attribute("aria-pressed", "false")
    expect(bracket.locator("[data-bracket-intro]")).to_be_visible()
    assert _picks_text(bracket) == before
    assert bracket.locator("[role=button]").count() == 0
    assert browser_page.problems == []


def test_picking_an_underdog_moves_them_on_and_changes_the_champion_line(browser_page):
    page = browser_page.page
    browser_page.open(PAGES["playoff"])
    bracket = page.locator("section[aria-labelledby=bracket-title]")
    toggle = bracket.locator("[data-bracket-toggle]")
    if toggle.count() == 0 or not toggle.is_visible():
        pytest.skip("no games left to pick")
    toggle.click()

    # The earliest unplayed game that feeds another one.
    game = bracket.locator(".bracket-game.is-projected:not([data-game=final])").first
    team = game.locator("[data-row]:not(.is-winner)").get_attribute("data-pick-team")
    underdog = game.locator(f"[data-row][data-pick-team='{team}']")    # by name: "not the winner" changes on click
    underdog.click()

    expect(underdog).to_have_attribute("aria-pressed", "true")
    expect(game.locator("[data-row].is-winner")).to_have_count(1)
    # They show up again in the next round, where they now play.
    assert bracket.locator(f"[data-row][data-pick-team='{team}']").count() >= 2
    expect(bracket.locator("[data-champion-heading]")).to_have_text("Your champion")
    # The seed is on the card's second line; it isn't repeated in the name.
    expect(bracket.locator("[data-champion-name] .team-lead")).to_have_count(0)

    # The keyboard works too: Enter on the other side picks it back.
    game.locator(f"[data-row]:not([data-pick-team='{team}'])").focus()
    page.keyboard.press("Enter")
    expect(underdog).to_have_attribute("aria-pressed", "false")
    assert browser_page.problems == []


def test_the_interactive_bracket_still_fits_a_small_phone(browser_page):
    page = browser_page.page
    page.set_viewport_size({"width": 360, "height": 800})
    browser_page.open(PAGES["playoff"])
    toggle = page.locator("[data-bracket-toggle]")
    if toggle.count() == 0 or not toggle.is_visible():
        pytest.skip("no games left to pick")
    toggle.click()
    page.locator(".bracket-game.is-projected [data-row]:not(.is-winner)").first.click()
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    assert browser_page.problems == []


def test_the_season_record_fits_a_phone_and_opens_week_by_week(browser_page):
    """The record table once spilled off a phone screen (seven columns)."""
    page = browser_page.page
    page.set_viewport_size({"width": 390, "height": 800})
    browser_page.open(PAGES["this week"])
    record = page.locator("section[aria-labelledby=record]")
    if record.count() == 0:
        pytest.skip("no graded games yet")
    record.locator("summary").click()
    expect(record.locator("tbody tr").first).to_be_visible()
    assert page.evaluate("""() => {
        const wrap = document.querySelector('section[aria-labelledby=record] .overflow-x-auto');
        return wrap.scrollWidth <= wrap.clientWidth + 1;
    }""")
    # "Week 4" must not wrap onto two lines.
    label = record.locator("tbody th").first
    assert label.evaluate("el => el.getBoundingClientRect().height") < 60
    assert browser_page.problems == []


def test_a_team_page_opens_from_the_rankings(browser_page):
    browser_page.open(PAGES["rankings"])
    page = browser_page.page
    page.locator(".stat-table .team-link").first.click()
    expect(page.locator("h2.page-title")).to_be_visible()
    expect(page.locator(".logo-lg")).to_have_count(1)
    assert browser_page.problems == []
