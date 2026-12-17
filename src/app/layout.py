"""The frame every page of the results site shares: the styles, the top bar with the page links, and
small helpers for sections, figures, tables and numbers. Plain HTML and CSS; nothing is loaded from
the internet, so the site works offline. Light or dark follows the viewer's system setting."""

import html

SITE_TITLE = "Retrieve Your Document"
# The pages, in the order of the top bar: (address, name in the top bar).
NAV = [("/", "Overview"), ("/chunks", "Chunk types"), ("/beyond", "Beyond retrieval"),
       ("/models", "Models"), ("/judge", "Judge"), ("/method", "Method"), ("/pipeline", "Pipeline run")]

STYLE = """
:root {
  --page: #f9f9f9; --surface: #ffffff; --ink: #191919; --ink-2: #666666; --grid: #e7e7e7;
  --baseline: #c2c2c2; --hover: rgba(0, 0, 0, 0.035); --border: #e7e7e7;
  --accent: #257de0; --reference: #9c9c9c;
  --plain: #6a4ce2; --path: #f47230; --enriched: #00b894;
  --correct: #0aac23; --partly: #fbb315; --no-answer: #c2c2c2; --wrong: #dc3c3d; --on-gray: #191919;
  --h0: #84b9f3; --h1: #6aabf1; --h2: #519ced; --h3: #338ced; --h4: #257de0;
  --h5: #2370cd; --h6: #1b64be; --h7: #1757ac; --h8: #0f4a96;
  --on-h-low: #191919; --on-h-high: #ffffff;
}
@media (prefers-color-scheme: dark) {
  :root {
    --page: #0b0b0b; --surface: #191919; --ink: #efefef; --ink-2: #9c9c9c; --grid: #303030;
    --baseline: #474747; --hover: rgba(255, 255, 255, 0.05); --border: #303030;
    --accent: #338ced; --reference: #666666;
    --plain: #9887ef; --path: #e76624; --enriched: #00a888;
    --no-answer: #474747; --on-gray: #efefef;
    --h0: #1757ac; --h1: #1b64be; --h2: #2370cd; --h3: #257de0; --h4: #338ced;
    --h5: #519ced; --h6: #6aabf1; --h7: #84b9f3; --h8: #9dc8f7;
    --on-h-low: #ffffff; --on-h-high: #191919;
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink); line-height: 1.55; font-size: 16px;
       font-family: system-ui, -apple-system, "Segoe UI", sans-serif; }
a { color: var(--accent); }
.topbar { background: var(--surface); border-bottom: 1px solid var(--border); }
.topbar .inner { max-width: 1000px; margin: 0 auto; padding: 0 24px; display: flex; flex-wrap: wrap;
                 align-items: center; gap: 4px 24px; min-height: 56px; }
.topbar .site { font-weight: 700; color: var(--ink); text-decoration: none; margin-right: auto; }
.topbar nav { display: flex; flex-wrap: nowrap; gap: 18px; overflow-x: auto; max-width: 100%; }
.topbar nav a { color: var(--ink-2); text-decoration: none; padding: 16px 0 14px 0; font-size: 15px;
                border-bottom: 2px solid transparent; white-space: nowrap; }
@media (max-width: 760px) { .topbar .site { padding-top: 12px; } .topbar nav a { padding: 8px 0 10px 0; }
                            h1 { font-size: 26px; } .lede { font-size: 16px; } section.block { padding: 18px 16px; } }
.topbar nav a:hover { color: var(--ink); }
.topbar nav a[aria-current="page"] { color: var(--ink); border-bottom-color: var(--ink); font-weight: 600; }
main { max-width: 1000px; margin: 0 auto; padding: 8px 24px 48px 24px; }
.intro { padding: 32px 0 12px 0; }
.eyebrow { text-transform: uppercase; letter-spacing: 0.08em; font-size: 12px; color: var(--ink-2);
           font-weight: 600; margin: 0 0 8px 0; }
h1 { font-size: 32px; line-height: 1.2; margin: 0 0 14px 0; max-width: 860px; letter-spacing: -0.01em; }
.lede { font-size: 18px; color: var(--ink-2); max-width: 800px; margin: 0; }
.facts-line { margin: 18px 0 0 0; color: var(--ink-2); font-size: 14px; }
.facts-line b { color: var(--ink); }
section.block { background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
                padding: 24px 28px; margin: 20px 0; }
h2 { font-size: 22px; line-height: 1.3; margin: 0 0 6px 0; max-width: 820px; }
h3 { font-size: 17px; margin: 22px 0 6px 0; }
.deck { color: var(--ink-2); font-size: 15px; margin: 0 0 14px 0; max-width: 820px; }
p { max-width: 820px; }
figure { margin: 8px 0 0 0; }
.plot { overflow-x: auto; }
svg.chart { width: 100%; min-width: 640px; height: auto; display: block; }
svg.chart text { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; }
figcaption { color: var(--ink-2); font-size: 14px; margin-top: 6px; max-width: 820px; }
details { margin-top: 10px; }
summary { cursor: pointer; color: var(--accent); font-size: 14px; width: fit-content; }
summary:focus-visible, a:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
table { border-collapse: collapse; font-size: 14px; margin: 10px 0 4px 0; display: block;
        overflow-x: auto; max-width: 100%; }
th, td { padding: 6px 12px; text-align: left; border-bottom: 1px solid var(--border); vertical-align: top; }
thead th { color: var(--ink-2); font-weight: 600; font-size: 13px; border-bottom: 1px solid var(--baseline); }
.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
tbody th { font-weight: 400; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 14px; color: var(--ink); margin: 4px 0 6px 0; }
.key { display: inline-flex; align-items: center; gap: 6px; }
.swatch { width: 12px; height: 12px; border-radius: 3px; display: inline-block; }
.symbol { color: var(--ink); font-weight: 600; }
.chart .grid { stroke: var(--grid); stroke-width: 1; }
.chart .baseline { stroke: var(--baseline); stroke-width: 1; }
.chart .ref { stroke: var(--ink-2); stroke-width: 1.5; stroke-dasharray: 4 3; }
.chart .whisker { stroke: var(--ink-2); stroke-width: 1.5; }
.chart .join { stroke: var(--baseline); stroke-width: 2; }
.chart .dot { stroke: var(--surface); stroke-width: 2; }
.chart .hole { fill: var(--surface); }
.chart .hit { fill: transparent; }
.chart .row:hover .hit { fill: var(--hover); }
.chart .t-ink { fill: var(--ink); }
.chart .t-muted { fill: var(--ink-2); }
.chart .c-accent { fill: var(--accent); } .swatch.c-accent { background: var(--accent); }
.chart .c-reference { fill: var(--reference); } .swatch.c-reference { background: var(--reference); }
.chart .c-plain { fill: var(--plain); } .swatch.c-plain { background: var(--plain); }
.chart .c-path { fill: var(--path); } .swatch.c-path { background: var(--path); }
.chart .c-enriched { fill: var(--enriched); } .swatch.c-enriched { background: var(--enriched); }
.chart .c-correct { fill: var(--correct); } .swatch.c-correct { background: var(--correct); }
.chart .c-partly { fill: var(--partly); } .swatch.c-partly { background: var(--partly); }
.chart .c-no_answer { fill: var(--no-answer); } .swatch.c-no_answer { background: var(--no-answer); }
.chart .c-wrong { fill: var(--wrong); } .swatch.c-wrong { background: var(--wrong); }
.chart .on-c-correct, .chart .on-c-partly { fill: #191919; }
.chart .on-c-no_answer { fill: var(--on-gray); }
.chart .on-c-wrong { fill: #ffffff; }
table.heat td { min-width: 76px; }
.h0 { background: var(--h0); } .h1 { background: var(--h1); } .h2 { background: var(--h2); }
.h3 { background: var(--h3); } .h4 { background: var(--h4); } .h5 { background: var(--h5); }
.h6 { background: var(--h6); } .h7 { background: var(--h7); } .h8 { background: var(--h8); }
.h0, .h1, .h2, .h3 { color: var(--on-h-low); }
.h5, .h6, .h7, .h8 { color: var(--on-h-high); }
.h4 { color: #191919; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px; margin-top: 8px; }
.cards.two { grid-template-columns: repeat(2, minmax(0, 1fr)); }
@media (max-width: 760px) { .cards.two { grid-template-columns: 1fr; } }
.card { border: 1px solid var(--border); border-radius: 10px; padding: 16px 18px; text-decoration: none;
        color: var(--ink); display: block; background: var(--surface); }
a.card:hover { border-color: var(--baseline); background: var(--hover); }
.card .figure { font-size: 26px; font-weight: 700; display: block; line-height: 1.2; }
.card .claim { display: block; margin-top: 4px; }
.card .interval { display: block; color: var(--ink-2); font-size: 14px; margin-top: 4px; }
.card .more { display: block; color: var(--accent); font-size: 14px; margin-top: 8px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-top: 8px; }
.tile { border: 1px solid var(--border); border-radius: 10px; padding: 14px 18px; }
.tile .figure { font-size: 28px; font-weight: 700; display: block; }
.tile .what { display: block; }
.tile .count { display: block; color: var(--ink-2); font-size: 14px; }
.example { border: 1px solid var(--border); border-radius: 10px; padding: 18px 20px; margin: 16px 0 0 0; }
.example h3 { margin: 0 0 2px 0; }
.example .meta { color: var(--ink-2); font-size: 13px; margin: 0 0 10px 0; }
.example .question { font-size: 17px; font-weight: 600; margin: 0 0 12px 0; }
.example .columns { display: grid; grid-template-columns: minmax(0, 5fr) minmax(0, 7fr); gap: 20px; }
@media (max-width: 760px) { .example .columns { grid-template-columns: 1fr; } }
.example .heading { font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--ink-2);
                    font-weight: 600; margin: 0 0 6px 0; }
.chunk { background: var(--page); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px;
         margin: 0 0 8px 0; font-size: 13px; }
.chunk .path { color: var(--ink-2); font-size: 12px; margin-bottom: 4px; }
.chunk pre { margin: 0; white-space: pre-wrap; font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 12px; }
.answer { display: grid; grid-template-columns: 112px 1fr; gap: 10px; padding: 7px 0;
          border-bottom: 1px solid var(--border); font-size: 14px; }
.answer:last-child { border-bottom: 0; }
.answer .who { font-weight: 600; font-size: 13px; }
.answer .said { white-space: pre-wrap; }
.chip { display: inline-flex; align-items: center; gap: 4px; font-size: 12px; font-weight: 600;
        border-radius: 999px; padding: 1px 8px; margin-top: 3px; white-space: nowrap; }
.chip.correct { background: var(--correct); color: #191919; }
.chip.partly { background: var(--partly); color: #191919; }
.chip.no_answer { background: var(--no-answer); color: var(--on-gray); }
.chip.wrong { background: var(--wrong); color: #ffffff; }
.example .note { margin: 0 0 14px 0; font-size: 15px; background: var(--page); border-radius: 8px;
                 padding: 10px 12px; max-width: none; }
.pipeline { display: flex; flex-wrap: wrap; gap: 8px; margin: 10px 0 4px 0; padding: 0; list-style: none; }
.pipeline li { border: 1px solid var(--border); border-radius: 8px; padding: 8px 12px; font-size: 14px;
               background: var(--page); }
.pipeline li b { display: block; }
.pipeline li span { color: var(--ink-2); font-size: 13px; }
.steps { padding-left: 20px; }
.steps li { margin: 6px 0; }
code, pre.command { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 13px; }
pre.command { background: var(--page); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px;
              overflow-x: auto; }
footer { max-width: 1000px; margin: 0 auto; padding: 0 24px 40px 24px; color: var(--ink-2); font-size: 13px; }
"""


def esc(value):
    """Text made safe for HTML."""
    return html.escape(str(value))


def number(value, digits=1):
    """A number with the given digits ('–' when there is none)."""
    if value is None:
        return "–"
    return f"{value:.{digits}f}"


def signed(value, digits=1):
    """A difference with its sign: +25.7, −1.1 (a real minus sign), 0.0."""
    if value is None:
        return "–"
    text = f"{abs(value):.{digits}f}"
    if round(value, digits) > 0:
        return "+" + text
    if round(value, digits) < 0:
        return "−" + text
    return text


def span(low, high, sign=False):
    """A 95% interval as text: '23.5 to 28.0' (with signs for differences)."""
    if sign:
        return f"{signed(low)} to {signed(high)}"
    return f"{number(low)} to {number(high)}"


def is_tie(low, high):
    """A difference is a tie when its 95% interval holds 0."""
    return low <= 0 <= high


def page(path, title, eyebrow, heading, lede, body, facts="", reload_seconds=None):
    """A whole page: the top bar with the page links, the heading and lede, the sections, the footer.
    reload_seconds: the browser loads the page again after that many seconds (for a run in progress)."""
    links = []
    for href, name in NAV:
        current = ' aria-current="page"' if href == path else ""
        links.append(f'<a href="{href}"{current}>{esc(name)}</a>')
    facts_html = f'<p class="facts-line">{facts}</p>' if facts else ""
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        + (f"<meta http-equiv='refresh' content='{int(reload_seconds)}'>" if reload_seconds else "")
        + f"<title>{esc(title)} · {SITE_TITLE}</title><style>{STYLE}</style></head><body>"
        f"<header class='topbar'><div class='inner'><a class='site' href='/'>{SITE_TITLE}</a>"
        f"<nav aria-label='Pages'>{''.join(links)}</nav></div></header>"
        f"<main><div class='intro'><p class='eyebrow'>{esc(eyebrow)}</p><h1>{esc(heading)}</h1>"
        f"<p class='lede'>{lede}</p>{facts_html}</div>"
        f"{body}</main>"
        "<footer>Scores are out of 100: a correct answer counts 1, a partly correct answer 0.5. The labels come "
        "from an LLM judge (Claude Sonnet); no person has checked them. A difference is shown with its 95% "
        "interval, and it is a tie when the interval holds 0. Everything on these pages is read from the "
        "committed files of the project; nothing is run again unless you start a fresh judge run or a "
        "pipeline run (see the Pipeline run page).</footer>"
        "</body></html>"
    )


def section(heading, deck, content, anchor=None):
    """One section: a headline that states the finding, a line on what is shown, then the content."""
    anchor_attr = f' id="{esc(anchor)}"' if anchor else ""
    deck_html = f'<p class="deck">{deck}</p>' if deck else ""
    return f'<section class="block"{anchor_attr}><h2>{esc(heading)}</h2>{deck_html}{content}</section>'


def figure(chart, numbers, legend_html="", note=""):
    """A chart with its legend above it, a note under it, and its numbers in a table that opens on click."""
    note_html = f"<figcaption>{note}</figcaption>" if note else ""
    return (f"<figure>{legend_html}<div class='plot'>{chart}</div>{note_html}"
            f"<details><summary>Show the numbers</summary>{numbers}</details></figure>")


def table(head, rows, numeric_from=1):
    """A plain table. Cells are text (escaped here); columns from numeric_from on hold numbers."""
    parts = ["<table><thead><tr>"]
    for index, name in enumerate(head):
        cls = ' class="num"' if index >= numeric_from else ""
        parts.append(f"<th{cls}>{esc(name)}</th>")
    parts.append("</tr></thead><tbody>")
    for row in rows:
        parts.append("<tr>")
        for index, value in enumerate(row):
            cls = ' class="num"' if index >= numeric_from else ""
            parts.append(f"<td{cls}>{esc(value)}</td>")
        parts.append("</tr>")
    parts.append("</tbody></table>")
    return "".join(parts)


def card(figure_text, claim, interval_text, href, more):
    """A finding: its number, what it says, its interval, and a link to the page that explains it."""
    return (f'<a class="card" href="{href}"><span class="figure">{esc(figure_text)}</span>'
            f'<span class="claim">{esc(claim)}</span><span class="interval">{esc(interval_text)}</span>'
            f'<span class="more">{esc(more)} →</span></a>')


def tile(figure_text, what, count):
    """A single number with what it means and what it was counted from."""
    return (f'<div class="tile"><span class="figure">{esc(figure_text)}</span>'
            f'<span class="what">{esc(what)}</span><span class="count">{esc(count)}</span></div>')
