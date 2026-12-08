// This Week: re-order the games when a sort button is pressed.
//
// Every row carries its position under each sort (data-order-<sort>),
// worked out in Python (app/scenario_view.py SLATE_SORTS). This file only
// moves rows to those positions; it never decides what "best" means.
document.addEventListener("DOMContentLoaded", () => {
  const group = document.querySelector("[data-sort-buttons]");
  const body = document.querySelector("[data-sortable]");
  if (!group || !body) return;

  const buttons = [...group.querySelectorAll("button[data-sort]")];
  const rows = [...body.children];

  function sortBy(key) {
    const position = (row) => Number(row.getAttribute(`data-order-${key}`));
    rows.sort((a, b) => position(a) - position(b));
    body.append(...rows);              // append moves each row, in order
    for (const button of buttons) {
      button.setAttribute("aria-pressed", String(button.dataset.sort === key));
    }
  }

  for (const button of buttons) {
    button.addEventListener("click", () => sortBy(button.dataset.sort));
  }
  group.hidden = false;
});
