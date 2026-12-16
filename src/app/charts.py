"""Small SVG charts drawn on the server for the results site. No JavaScript: hovering a row shows its
numbers (an SVG <title>), and every chart on a page is followed by a table of its numbers.

Colours are CSS classes (defined in layout.STYLE), so the charts follow the page's light or dark mode:
  - chunk types:   c-plain, c-path, c-enriched   (violet, orange, aqua)
  - answer labels: c-correct, c-partly, c-no_answer, c-wrong   (status colours, always shown with a symbol)
  - c-accent for a single series, c-reference (grey) for what we compare against
Sizes follow the design guide: bars at most 24px thick with a 4px rounded end, dots of 11px with a
2px ring, hairline grid lines, a dashed reference line.
"""

import html

WIDTH = 880           # every chart is drawn 880 wide; the page scales it to the column
FONT = 13             # labels
SMALL = 12            # tick labels, values, notes
BAR = 18              # bar thickness
DOT = 5.5             # dot radius

# Answer labels in the order they are stacked, with their name, colour class and symbol.
LABEL_PARTS = [("correct", "correct", "c-correct", "✓"), ("partly", "partly", "c-partly", "◐"),
               ("no_answer", "no answer", "c-no_answer", "–"), ("wrong", "wrong", "c-wrong", "✗")]
# Chunk types with their name and colour class.
CHUNK_SERIES = [("plain", "plain", "c-plain"), ("with path", "with path", "c-path"),
                ("enriched", "enriched", "c-enriched")]


def esc(value):
    """Text made safe for HTML and SVG."""
    return html.escape(str(value))


def position(value, low, high, start, end):
    """Where a value falls between start and end, on a scale from low to high."""
    return start + (value - low) / (high - low) * (end - start)


def svg(height, label, body, width=WIDTH):
    """One drawing. The label names it for screen readers (the table under it has the numbers)."""
    return (f'<svg class="chart" viewBox="0 0 {width} {height:.0f}" role="img" aria-label="{esc(label)}" '
            f'xmlns="http://www.w3.org/2000/svg">{body}</svg>')


def text(x, y, content, cls="t-ink", anchor="start", size=FONT, bold=False):
    """A line of text in one of the text inks (never in a series colour)."""
    weight = ' font-weight="600"' if bold else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" text-anchor="{anchor}" font-size="{size}"{weight}>'
            f'{esc(content)}</text>')


def bar_path(x0, y, x1, height, radius=4):
    """A horizontal bar from x0 to x1: square at the baseline, rounded at its data end."""
    if x1 - x0 < 0.5:
        return ""
    r = min(radius, (x1 - x0) / 2, height / 2)
    return (f'M{x0:.1f},{y:.1f} H{x1 - r:.1f} A{r:.1f},{r:.1f} 0 0 1 {x1:.1f},{y + r:.1f} '
            f'V{y + height - r:.1f} A{r:.1f},{r:.1f} 0 0 1 {x1 - r:.1f},{y + height:.1f} H{x0:.1f} Z')


def column_path(x, base, top, width, radius=4):
    """A vertical column from the baseline up to top: square at the baseline, rounded at the top."""
    if base - top < 0.5:
        return ""
    r = min(radius, width / 2, (base - top) / 2)
    return (f'M{x:.1f},{base:.1f} V{top + r:.1f} A{r:.1f},{r:.1f} 0 0 1 {x + r:.1f},{top:.1f} '
            f'H{x + width - r:.1f} A{r:.1f},{r:.1f} 0 0 1 {x + width:.1f},{top + r:.1f} V{base:.1f} Z')


def x_grid(ticks, low, high, left, right, top, bottom, fmt):
    """Hairline grid lines across the plot, with their tick labels above it."""
    parts = []
    for tick in ticks:
        x = position(tick, low, high, left, right)
        parts.append(f'<line x1="{x:.1f}" y1="{top:.1f}" x2="{x:.1f}" y2="{bottom:.1f}" class="grid"/>')
        parts.append(text(x, top - 8, fmt(tick), "t-muted", "middle", SMALL))
    return "".join(parts)


def reference_line(x, top, bottom, label=None):
    """A dashed reference line (zero, or a value to compare with), with an optional label at its foot."""
    line = f'<line x1="{x:.1f}" y1="{top:.1f}" x2="{x:.1f}" y2="{bottom:.1f}" class="ref"/>'
    if label:
        line += text(x, bottom + 14, label, "t-muted", "middle", SMALL)
    return line


def row_start(y, height, tip):
    """Start a hoverable row: its tooltip, and a see-through box over the whole row to hover on."""
    return (f'<g class="row"><title>{esc(tip)}</title>'
            f'<rect class="hit" x="0" y="{y:.1f}" width="{WIDTH}" height="{height:.1f}"/>')


def row_label(row, middle):
    """The row's name on the left, with a second, smaller line if it has one."""
    if row.get("sub"):
        return (text(0, middle - 3, row["label"], "t-ink", size=FONT, bold=row.get("bold", False))
                + text(0, middle + 13, row["sub"], "t-muted", size=SMALL))
    return text(0, middle + 4.5, row["label"], "t-ink", size=FONT, bold=row.get("bold", False))


def whisker(x_low, x_high, middle):
    """A 95% interval: a line with short end caps."""
    return (f'<line x1="{x_low:.1f}" y1="{middle:.1f}" x2="{x_high:.1f}" y2="{middle:.1f}" class="whisker"/>'
            f'<line x1="{x_low:.1f}" y1="{middle - 5:.1f}" x2="{x_low:.1f}" y2="{middle + 5:.1f}" class="whisker"/>'
            f'<line x1="{x_high:.1f}" y1="{middle - 5:.1f}" x2="{x_high:.1f}" y2="{middle + 5:.1f}" class="whisker"/>')


def dot(x, middle, cls, hollow=False, radius=DOT):
    """A dot with a ring of the page colour; a hollow dot marks a tie."""
    mark = f'<circle cx="{x:.1f}" cy="{middle:.1f}" r="{radius}" class="dot {cls}"/>'
    if hollow:
        mark += f'<circle cx="{x:.1f}" cy="{middle:.1f}" r="{radius - 2.5}" class="hole"/>'
    return mark


def row_height(rows):
    """Rows with a second line need more room."""
    for row in rows:
        if row.get("sub"):
            return 44
    return 34


def bar_chart(rows, top_value, ticks, label, fmt=str, label_width=230, value_width=170):
    """Horizontal bars from 0, one row each. A row has: label, value, text (shown after the bar), tip,
    and may have: sub (second line), cls (colour class, default c-accent), low and high (95% interval)."""
    height_of_row = row_height(rows)
    left, right, top = label_width, WIDTH - value_width, 30
    bottom = top + height_of_row * len(rows)
    parts = [x_grid(ticks, 0, top_value, left, right, top, bottom, fmt)]
    y = top
    for row in rows:
        middle = y + height_of_row / 2
        x_end = position(row["value"], 0, top_value, left, right)
        parts.append(row_start(y, height_of_row, row["tip"]))
        parts.append(row_label(row, middle))
        parts.append(f'<path d="{bar_path(left, middle - BAR / 2, x_end, BAR)}" class="bar {row.get("cls", "c-accent")}"/>')
        value_x = x_end
        if row.get("low") is not None:
            x_low = position(row["low"], 0, top_value, left, right)
            x_high = position(row["high"], 0, top_value, left, right)
            parts.append(whisker(x_low, x_high, middle))
            value_x = x_high
        parts.append(text(value_x + 10, middle + 4.5, row["text"], "t-ink num", size=SMALL))
        parts.append("</g>")
        y += height_of_row
    parts.append(f'<line x1="{left}" y1="{top - 2}" x2="{left}" y2="{bottom}" class="baseline"/>')
    return svg(bottom + 8, label, "".join(parts))


def dot_chart(rows, low, high, ticks, label, fmt=str, zero=None, zero_label=None,
              label_width=250, value_width=170):
    """Dots with their 95% intervals, one row each (a forest plot when zero is given). A row has: label,
    value, low, high, text (shown on the right), tip, and may have: sub, cls (dot colour, default
    c-accent), hollow (an open dot: the interval holds 0, a tie). A row with only 'heading' starts a group."""
    height_of_row = row_height(rows)
    left, right, top = label_width, WIDTH - value_width, 30
    bottom = top + height_of_row * len(rows)
    parts = [x_grid(ticks, low, high, left, right, top, bottom, fmt)]
    if zero is not None:
        parts.append(reference_line(position(zero, low, high, left, right), top - 2, bottom, zero_label))
    y = top
    for row in rows:
        middle = y + height_of_row / 2
        if "heading" in row:
            parts.append(text(0, middle + 4.5, row["heading"], "t-ink", size=FONT, bold=True))
            y += height_of_row
            continue
        parts.append(row_start(y, height_of_row, row["tip"]))
        parts.append(row_label(row, middle))
        if row.get("low") is not None:
            parts.append(whisker(position(row["low"], low, high, left, right),
                                 position(row["high"], low, high, left, right), middle))
        parts.append(dot(position(row["value"], low, high, left, right), middle, row.get("cls", "c-accent"),
                         row.get("hollow", False)))
        parts.append(text(right + 14, middle + 4.5, row["text"], "t-ink num", size=SMALL))
        parts.append("</g>")
        y += height_of_row
    extra = 22 if zero_label else 8
    return svg(bottom + extra, label, "".join(parts))


def dumbbell_chart(rows, series, low, high, ticks, label, fmt=str, label_width=170, value_width=150):
    """One row per item with a dot for each series on a shared scale, joined by a line from the lowest to
    the highest. series: (key, name, cls). A row has: label, values {key: value}, text (on the right), tip."""
    height_of_row = row_height(rows)
    left, right, top = label_width, WIDTH - value_width, 30
    bottom = top + height_of_row * len(rows)
    parts = [x_grid(ticks, low, high, left, right, top, bottom, fmt)]
    y = top
    for row in rows:
        middle = y + height_of_row / 2
        xs = [position(row["values"][key], low, high, left, right) for key, _, _ in series]
        parts.append(row_start(y, height_of_row, row["tip"]))
        parts.append(row_label(row, middle))
        parts.append(f'<line x1="{min(xs):.1f}" y1="{middle:.1f}" x2="{max(xs):.1f}" y2="{middle:.1f}" class="join"/>')
        for (key, name, cls), x in zip(series, xs):
            parts.append(dot(x, middle, cls))
        parts.append(text(right + 14, middle + 4.5, row["text"], "t-ink num", size=SMALL))
        parts.append("</g>")
        y += height_of_row
    return svg(bottom + 8, label, "".join(parts))


def stacked_chart(rows, label, parts_spec=LABEL_PARTS, label_width=200, end_width=80):
    """100% stacked bars, one row each, with a 2px gap between the parts. parts_spec: (key, name, cls,
    symbol). A row has: label, shares {key: percent}, end (text after the bar), tip, and may have: sub.
    A row with only 'heading' starts a group. A part wide enough shows its percent."""
    height_of_row = row_height(rows)
    left, right, top = label_width, WIDTH - end_width, 8
    bottom = top + height_of_row * len(rows)
    parts = []
    y = top
    for row in rows:
        middle = y + height_of_row / 2
        if "heading" in row:
            parts.append(text(0, middle + 4.5, row["heading"], "t-ink", size=FONT, bold=True))
            y += height_of_row
            continue
        parts.append(row_start(y, height_of_row, row["tip"]))
        parts.append(row_label(row, middle))
        total = sum(row["shares"].get(key, 0) for key, _, _, _ in parts_spec) or 1
        x = left
        shown = [(key, cls) for key, _, cls, _ in parts_spec if row["shares"].get(key, 0) > 0]
        for number, (key, cls) in enumerate(shown):
            share = row["shares"][key]
            width = share / total * (right - left)
            last = number == len(shown) - 1
            x0 = x + (1 if number > 0 else 0)                  # half of the 2px gap on each side
            x1 = x + width - (0 if last else 1)
            if last:
                parts.append(f'<path d="{bar_path(x0, middle - BAR / 2, x1, BAR)}" class="bar {cls}"/>')
            elif x1 > x0:
                parts.append(f'<rect x="{x0:.1f}" y="{middle - BAR / 2:.1f}" width="{x1 - x0:.1f}" '
                             f'height="{BAR}" class="bar {cls}"/>')
            if x1 - x0 >= 34:
                parts.append(text((x0 + x1) / 2, middle + 4, f"{share:.0f}%", "on-" + cls, "middle", 11))
            x += width
        parts.append(text(right + 12, middle + 4.5, row["end"], "t-ink num", size=SMALL))
        parts.append("</g>")
        y += height_of_row
    return svg(bottom + 6, label, "".join(parts))


def column_panels(panels, series, top_value, ticks, label, fmt=str, panel_height=190):
    """Small multiples: one panel per item, each with a column per series on the same scale.
    panels: list of {title, values {key: value}, tips {key: tip}}; series: (key, name, cls)."""
    axis = 40
    gap = 28
    panel_width = (WIDTH - axis - gap * (len(panels) - 1)) / len(panels)
    top, base = 34, 34 + panel_height
    column = min(46, panel_width / (len(series) + 1.5))
    spacing = (panel_width - column * len(series)) / (len(series) + 1)
    parts = []
    for tick in ticks:
        y = position(tick, 0, top_value, base, top)
        parts.append(text(axis - 8, y + 4, fmt(tick), "t-muted", "end", SMALL))
    for number, panel in enumerate(panels):
        x_panel = axis + number * (panel_width + gap)
        parts.append(text(x_panel, 16, panel["title"], "t-ink", size=FONT, bold=True))
        for tick in ticks:
            y = position(tick, 0, top_value, base, top)
            parts.append(f'<line x1="{x_panel:.1f}" y1="{y:.1f}" x2="{x_panel + panel_width:.1f}" y2="{y:.1f}" class="grid"/>')
        for index, (key, name, cls) in enumerate(series):
            value = panel["values"][key]
            x = x_panel + spacing + index * (column + spacing)
            y = position(value, 0, top_value, base, top)
            parts.append(f'<g class="row"><title>{esc(panel["tips"][key])}</title>')
            parts.append(f'<rect class="hit" x="{x - spacing / 2:.1f}" y="{top - 20}" width="{column + spacing:.1f}" '
                         f'height="{base - top + 40}"/>')
            parts.append(f'<path d="{column_path(x, base, y, column)}" class="bar {cls}"/>')
            parts.append(text(x + column / 2, y - 6, fmt(value), "t-ink num", "middle", SMALL))
            parts.append(text(x + column / 2, base + 16, name, "t-muted", "middle", SMALL))
            parts.append("</g>")
        parts.append(f'<line x1="{x_panel:.1f}" y1="{base:.1f}" x2="{x_panel + panel_width:.1f}" y2="{base:.1f}" class="baseline"/>')
    return svg(base + 26, label, "".join(parts))


def scatter_chart(points, x_range, y_range, x_ticks, y_ticks, x_title, y_title, label, fmt_x=str, fmt_y=str):
    """One series of points with a name next to each. A point has: label, x, y, tip, and may have:
    anchor ('start' or 'end') and dx, dy to move its name away from its neighbours."""
    left, right, top, bottom = 56, WIDTH - 30, 26, 330
    parts = []
    for tick in y_ticks:
        y = position(tick, y_range[0], y_range[1], bottom, top)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" class="grid"/>')
        parts.append(text(left - 8, y + 4, fmt_y(tick), "t-muted", "end", SMALL))
    for tick in x_ticks:
        x = position(tick, x_range[0], x_range[1], left, right)
        parts.append(text(x, bottom + 18, fmt_x(tick), "t-muted", "middle", SMALL))
    parts.append(f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" class="baseline"/>')
    parts.append(text((left + right) / 2, bottom + 40, x_title, "t-muted", "middle", SMALL))
    parts.append(text(left - 44, top - 12, y_title, "t-muted", "start", SMALL))
    for point in points:
        x = position(point["x"], x_range[0], x_range[1], left, right)
        y = position(point["y"], y_range[0], y_range[1], bottom, top)
        anchor = point.get("anchor", "start")
        dx = point.get("dx", 10 if anchor == "start" else -10)
        parts.append(f'<g class="row"><title>{esc(point["tip"])}</title>')
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="14" class="hit"/>')
        parts.append(dot(x, y, "c-accent"))
        parts.append(text(x + dx, y + 4 + point.get("dy", 0), point["label"], "t-ink", anchor, SMALL))
        parts.append("</g>")
    return svg(bottom + 50, label, "".join(parts))


def legend(items):
    """A legend above a chart. items: (name, cls) or (name, cls, symbol)."""
    keys = []
    for item in items:
        name, cls = item[0], item[1]
        symbol = f'<span class="symbol">{esc(item[2])}</span>' if len(item) > 2 else ""
        keys.append(f'<span class="key"><span class="swatch {cls}"></span>{symbol}{esc(name)}</span>')
    return '<div class="legend">' + "".join(keys) + "</div>"


def label_legend():
    """The legend of the answer labels, each with its symbol."""
    return legend([(name, cls, symbol) for _, name, cls, symbol in LABEL_PARTS])


def chunk_legend():
    """The legend of the three chunk types."""
    return legend([(name, cls) for _, name, cls in CHUNK_SERIES])


def heat_class(value, low, high):
    """Shade h0 (lowest) to h8 (highest) of the blue ramp for a heat-table cell."""
    if high <= low:
        return "h4"
    step = round((value - low) / (high - low) * 8)
    return f"h{min(8, max(0, step))}"


def heat_table(head, rows, low, high, fmt=lambda v: f"{v:.1f}"):
    """A table whose number cells are shaded by value (darker = higher). rows: [label, value, ...]."""
    parts = ['<table class="heat"><thead><tr>']
    for number, name in enumerate(head):
        parts.append(f'<th class="{"" if number == 0 else "num"}">{esc(name)}</th>')
    parts.append("</tr></thead><tbody>")
    for row in rows:
        parts.append(f"<tr><th scope=\"row\">{esc(row[0])}</th>")
        for value in row[1:]:
            if value is None:
                parts.append('<td class="num">–</td>')
            else:
                parts.append(f'<td class="num {heat_class(value, low, high)}">{esc(fmt(value))}</td>')
        parts.append("</tr>")
    parts.append("</tbody></table>")
    return "".join(parts)
