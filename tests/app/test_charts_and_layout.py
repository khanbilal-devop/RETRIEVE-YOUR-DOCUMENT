"""Tests for the SVG charts (src/app/charts.py) and the page frame helpers (src/app/layout.py)."""

import xml.etree.ElementTree as ET

from src.app import charts, layout


def parse(svg):
    """The drawing as XML (fails if it is not well-formed)."""
    return ET.fromstring(svg)


def row(label="A", value=50.0, **extra):
    return dict({"label": label, "value": value, "low": value - 5, "high": value + 5, "text": f"{value}",
                 "tip": f"{label} is {value}"}, **extra)


def test_position_maps_a_scale():
    assert charts.position(5, 0, 10, 100, 200) == 150
    assert charts.position(0, 0, 10, 100, 200) == 100


def test_a_zero_bar_draws_nothing_and_corners_fit_small_bars():
    assert charts.bar_path(10, 0, 10, 18) == ""
    assert charts.column_path(0, 100, 100, 20) == ""
    assert "A2.0,2.0" in charts.bar_path(0, 0, 4, 18)          # a 4px bar gets 2px corners, not 4px


def test_every_chart_is_well_formed():
    series = [("x", "x", "c-plain"), ("y", "y", "c-path")]
    drawings = [
        charts.bar_chart([row(), row("B", 20.0, sub="second line")], 100, [0, 50, 100], "bars"),
        charts.dot_chart([{"heading": "Group"}, row(), row("B", -1.0, hollow=True)], -10, 100, [0, 50], "dots",
                         zero=0, zero_label="none"),
        charts.dumbbell_chart([{"label": "A", "values": {"x": 10, "y": 20}, "text": "+10", "tip": "A"}], series,
                              0, 30, [0, 10, 20, 30], "dumbbell"),
        charts.stacked_chart([{"heading": "Group"}, {"label": "A", "shares": {"correct": 60, "partly": 40},
                                                     "end": "80.0", "tip": "A"}], "stacked"),
        charts.column_panels([{"title": "P", "values": {"x": 10, "y": 20}, "tips": {"x": "x", "y": "y"}}], series,
                             40, [0, 20, 40], "columns"),
        charts.scatter_chart([{"label": "A", "x": 1, "y": 2, "tip": "A", "anchor": "end", "dy": 5}], (0, 10), (0, 10),
                             [0, 10], [0, 10], "x", "y", "scatter"),
    ]
    for svg in drawings:
        root = parse(svg)
        assert root.get("role") == "img" and root.get("aria-label")


def test_chart_text_is_escaped():
    svg = charts.bar_chart([row("<script>", tip='say "hi" & go')], 100, [0, 100], "a <b> chart")
    assert "&lt;script&gt;" in svg and "<script>" not in svg
    parse(svg)


def test_rows_have_a_tooltip_and_a_hover_box():
    svg = charts.dot_chart([row("A", tip="A: 50 (45 to 55)")], 0, 100, [0, 100], "dots")
    assert "<title>A: 50 (45 to 55)</title>" in svg and 'class="hit"' in svg


def test_stacked_parts_fill_the_bar_and_skip_empty_ones():
    svg = charts.stacked_chart([{"label": "A", "shares": {"correct": 25, "wrong": 25, "partly": 0},
                                 "end": "50", "tip": "A"}], "stacked", label_width=200, end_width=80)
    assert "c-partly" not in svg                                # an empty part is not drawn
    assert svg.count("25%") == 2                                # each part shows its own share
    assert 'width="299.0"' in svg                               # and takes half the bar (600px, less the gap)


def test_heat_classes_stay_on_the_ramp():
    assert charts.heat_class(0, 10, 20) == "h0"
    assert charts.heat_class(30, 10, 20) == "h8"
    assert charts.heat_class(15, 10, 20) == "h4"
    assert charts.heat_class(5, 5, 5) == "h4"                   # one value only


def test_heat_table_shows_a_dash_for_no_value():
    html = charts.heat_table(["Name", "Value"], [["<a>", None], ["b", 2.0]], 0, 2)
    assert "&lt;a&gt;" in html and "–" in html and 'class="num h8"' in html


def test_label_legend_has_the_symbols():
    html = charts.label_legend()
    for symbol in ["✓", "◐", "–", "✗"]:
        assert symbol in html


def test_numbers_and_differences():
    assert layout.signed(25.7) == "+25.7"
    assert layout.signed(-1.1) == "−1.1"                       # a real minus sign
    assert layout.signed(0.04) == "0.0"
    assert layout.signed(None) == "–" and layout.number(None) == "–"
    assert layout.span(-1.0, 1.6, True) == "−1.0 to +1.6"
    assert layout.is_tie(-0.1, 0.6) and not layout.is_tie(0.1, 0.6)


def test_table_escapes_and_aligns_numbers():
    html = layout.table(["Name", "Score"], [["<b>", "1.0"]])
    assert "&lt;b&gt;" in html and '<td class="num">1.0</td>' in html


def test_page_marks_the_current_link():
    html = layout.page("/models", "Models", "Models", "A <heading>", "lede", "<p>body</p>")
    assert 'href="/models" aria-current="page"' in html
    assert html.split("<body>")[1].count('aria-current="page"') == 1
    assert "A &lt;heading&gt;" in html and "no person has checked them" in html
