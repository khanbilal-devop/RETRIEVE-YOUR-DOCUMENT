"""Tests for the PDF parser that uses PyMuPDF (src/parsing/pdf/pymupdf_parser.py)
and its runner (src/parsing/pdf/pymupdf_runner.py).

Most tests feed small pieces to one function and check what comes out. The last group makes a
tiny PDF in a temporary folder and parses it from start to end, so the tests never touch the real
data. Tests are grouped by the rule they protect, and each group and each test has a plain-English
comment.
"""

import json
from types import SimpleNamespace

import pymupdf

from src.parsing.pdf import pymupdf_parser as parser
from src.parsing.pdf import pymupdf_runner as runner


# ---- helpers used by the tests ---------------------------------------------


def line(text, x=100.0):
    """A line of text as read_lines gives it: the text and how far from the left it starts."""
    return {"text": text, "x": x}


def make_pdf(path, pages, outline=None):
    """Make a PDF. `pages` is a list of pages; a page is a list of (x, y, text, bold) lines.
    `outline` is a list of [level, title, page] for the bookmarks of the file."""
    document = pymupdf.open()
    for lines in pages:
        page = document.new_page()
        for x, y, text, bold in lines:
            page.insert_text((x, y), text, fontsize=10, fontname="hebo" if bold else "helv")
    if outline:
        document.set_toc(outline)
    document.save(path)
    document.close()


# ============================================================================
# GROUP 1: cleaning the text
# The PDFs of this dataset store some characters in an odd way.
# ============================================================================


def test_the_rupee_sign_and_ligatures_are_fixed():
    # U+FFFF is how these PDFs store the rupee sign, and "ﬀ" is two f's in one character.
    assert parser.clean("Price (Lakh ￿) Traﬀic") == "Price (Lakh ₹) Traffic"


def test_runs_of_spaces_become_one_space():
    assert parser.clean("  two   words  ") == "two words"


# ============================================================================
# GROUP 2: joining the lines of a paragraph
# A paragraph is wrapped over several lines in the PDF. We join them again.
# ============================================================================


def test_lines_are_joined_with_a_space():
    assert parser.join_lines(["first line", "second line"]) == "first line second line"


def test_a_word_split_at_the_end_of_a_line_is_closed_up():
    # "busi-" then "nesses" is the one word "businesses".
    assert parser.join_lines(["growing busi-", "nesses everywhere"]) == "growing businesses everywhere"


def test_a_hyphen_before_a_capital_letter_stays():
    # "Mon-" then "Sun" is a real hyphen: it stays, with no space after it.
    assert parser.join_lines(["open Mon-", "Sun"]) == "open Mon-Sun"


# ============================================================================
# GROUP 3: lists
# Bullets and numbers start a list item. Where the item sits tells its depth.
# ============================================================================


def test_a_bullet_line_is_a_list_item():
    pieces = parser.read_items([line("• Class: Sedan")])
    assert pieces == [{"type": "list", "ordered": False, "items": [{"text": "Class: Sedan", "x": 100.0}]}]


def test_a_numbered_line_is_an_ordered_list_item():
    pieces = parser.read_items([line("1. Park safely")])
    assert pieces[0]["ordered"] is True
    assert pieces[0]["items"][0]["text"] == "Park safely"


def test_a_line_further_right_continues_the_item_above():
    # The second line has no mark and sits to the right of the bullet: it is the same item.
    pieces = parser.read_items([line("• Fuel options:", 100), line("Petrol and diesel", 112)])
    assert [p["items"][0]["text"] for p in pieces] == ["Fuel options: Petrol and diesel"]


def test_a_line_without_a_mark_at_the_left_is_a_paragraph():
    pieces = parser.read_items([line("• Item", 100), line("A new paragraph", 80)])
    assert [p["type"] for p in pieces] == ["list", "paragraph"]


def test_bullets_under_a_numbered_item_make_one_list_with_depths():
    # A numbered item at x=146 with a bullet at x=168 under it: one list, the bullet one level deeper.
    pieces = parser.read_items([line("1. Lalbagh ATM", 146), line("• Address: West Gate", 168)])
    blocks = parser.join_pieces([{**piece, "page": 1} for piece in pieces])
    assert len(blocks) == 1
    assert blocks[0]["ordered"] is True
    assert [(item["text"], item["depth"]) for item in blocks[0]["items"]] == [("Lalbagh ATM", 0), ("Address: West Gate", 1)]


# ============================================================================
# GROUP 4: joining pieces over page breaks
# ============================================================================


def test_a_paragraph_that_goes_on_the_next_page_is_joined():
    blocks = [
        {"type": "paragraph", "text": "The Edge comes with", "page": 1},
        {"type": "paragraph", "text": "a six speed gearbox.", "page": 2},
    ]
    joined = parser.join_pieces(blocks)
    assert [b["text"] for b in joined] == ["The Edge comes with a six speed gearbox."]


def test_two_paragraphs_on_two_pages_stay_apart_when_the_first_is_finished():
    blocks = [
        {"type": "paragraph", "text": "The first paragraph ends here.", "page": 1},
        {"type": "paragraph", "text": "a second one starts.", "page": 2},
    ]
    assert len(parser.join_pieces(blocks)) == 2


def test_a_table_that_repeats_its_header_on_the_next_page_is_one_table():
    first = {"type": "table", "header": ["A", "B"], "rows": [["1", "2"]], "page": 1}
    second = {"type": "table", "header": ["A", "B"], "rows": [["3", "4"]], "page": 2}
    joined = parser.join_pieces([first, second])
    assert len(joined) == 1
    assert joined[0]["rows"] == [["1", "2"], ["3", "4"]]


# ============================================================================
# GROUP 5: nesting by heading
# ============================================================================


def test_blocks_are_grouped_under_their_headings():
    blocks = [
        {"type": "heading", "level": 1, "text": "Title", "page": 1},
        {"type": "heading", "level": 2, "text": "Overview", "page": 1},
        {"type": "paragraph", "text": "Some text.", "page": 1},
        {"type": "heading", "level": 2, "text": "Specs", "page": 2},
        {"type": "heading", "level": 3, "text": "Engine", "page": 2},
    ]
    top = parser.nest_blocks(blocks)
    title = top["sections"][0]
    assert [s["title"] for s in title["sections"]] == ["Overview", "Specs"]
    assert title["sections"][0]["blocks"][0]["text"] == "Some text."
    assert title["sections"][1]["sections"][0]["title"] == "Engine"


def test_location_holds_the_page_and_the_heading_above():
    blocks = [
        {"type": "heading", "level": 1, "text": "Title", "page": 1},
        {"type": "paragraph", "text": "Text.", "page": 3},
    ]
    top = parser.nest_blocks(blocks)
    assert top["sections"][0]["location"] == {"page": 1}
    assert top["sections"][0]["blocks"][0]["location"] == {"page": 3, "heading": "Title"}


# ============================================================================
# GROUP 6: a whole PDF, from start to end
# ============================================================================


def test_a_pdf_is_parsed_into_headings_a_list_and_a_paragraph(tmp_path):
    pdf = tmp_path / "doc.pdf"
    make_pdf(pdf, [[
        (72, 100, "Edge Sedan", True),
        (72, 130, "Overview", True),
        (72, 150, "A sedan for the city.", False),
        (146, 190, "1. Seats: 5", False),     # numbered, because a bullet is not in the plain PDF font
        (146, 205, "2. Boot: 480 L", False),
    ]], outline=[[1, "Edge Sedan", 1], [2, "Overview", 1]])
    content, missed = parser.parse_pdf_file(pdf)
    assert missed == []
    title = content["sections"][0]
    overview = title["sections"][0]
    assert (title["title"], title["level"]) == ("Edge Sedan", 1)
    assert (overview["title"], overview["level"]) == ("Overview", 2)
    kinds = [b["type"] for b in overview["blocks"]]
    assert kinds == ["paragraph", "list"]
    assert overview["blocks"][1]["ordered"] is True
    assert overview["blocks"][1]["ordered"] is True
    assert [i["text"] for i in overview["blocks"][1]["items"]] == ["Seats: 5", "Boot: 480 L"]


def test_a_bold_line_that_is_not_in_the_outline_is_a_deeper_heading(tmp_path):
    pdf = tmp_path / "doc.pdf"
    make_pdf(pdf, [[
        (72, 100, "Title", True),
        (72, 130, "X Variant Exclusive:", True),
        (72, 150, "Leather seats.", False),
    ]], outline=[[1, "Title", 1]])
    content, _ = parser.parse_pdf_file(pdf)
    deeper = content["sections"][0]["sections"][0]
    assert (deeper["title"], deeper["level"]) == ("X Variant Exclusive:", 2)
    assert deeper["blocks"][0]["text"] == "Leather seats."


def test_a_page_number_at_the_bottom_is_dropped(tmp_path):
    pdf = tmp_path / "doc.pdf"
    make_pdf(pdf, [[(72, 100, "Hello there.", False), (300, 780, "1", False)]])
    content, _ = parser.parse_pdf_file(pdf)
    assert [b["text"] for b in content["blocks"]] == ["Hello there."]


def test_an_outline_entry_that_is_not_in_the_text_is_reported(tmp_path):
    pdf = tmp_path / "doc.pdf"
    make_pdf(pdf, [[(72, 100, "Some text.", False)]], outline=[[1, "A heading that is not there", 1]])
    _, missed = parser.parse_pdf_file(pdf)
    assert missed == ["A heading that is not there"]


# ============================================================================
# GROUP 7: the runner
# It reads the registry, parses each listed PDF and saves one JSON file per document.
# ============================================================================


def make_corpus(tmp_path):
    """A tiny dataset with one PDF for the company "Acme", and its registry."""
    dataset, registry, parsed = tmp_path / "dataset", tmp_path / "registry", tmp_path / "parsed"
    (dataset / "Acme" / "pdf").mkdir(parents=True)
    make_pdf(dataset / "Acme" / "pdf" / "Guide.pdf", [[(72, 100, "Guide", True), (72, 130, "Some text.", False)]],
             outline=[[1, "Guide", 1]])
    (registry / "Acme" / "pdf").mkdir(parents=True)
    record = {"doc_id": "abc", "doc_key": ["guide"], "path": "Acme/pdf/Guide.pdf"}
    (registry / "Acme" / "pdf" / "registry.jsonl").write_text(json.dumps(record) + "\n")
    return dataset, registry, parsed


def test_the_runner_saves_one_json_file_per_pdf(tmp_path):
    dataset, registry, parsed = make_corpus(tmp_path)
    saved, problems = runner.run(dataset, registry, parsed)
    assert problems == []
    assert [path for path, _ in saved] == [parsed / "Acme" / "pdf" / "pymupdf" / "guide.json"]
    document = json.loads(saved[0][0].read_text(encoding="utf-8"))
    assert (document["format"], document["parser"], document["doc_id"]) == ("pdf", "pymupdf", "abc")
    assert document["content"]["sections"][0]["title"] == "Guide"


def test_a_pdf_that_cannot_be_read_is_reported_and_the_run_goes_on(tmp_path):
    dataset, registry, parsed = make_corpus(tmp_path)
    (dataset / "Acme" / "pdf" / "Broken.pdf").write_bytes(b"this is not a pdf")
    registry_file = registry / "Acme" / "pdf" / "registry.jsonl"
    broken = {"doc_id": "def", "doc_key": ["broken"], "path": "Acme/pdf/Broken.pdf"}
    registry_file.write_text(registry_file.read_text() + json.dumps(broken) + "\n")
    saved, problems = runner.run(dataset, registry, parsed)
    assert len(saved) == 1
    assert len(problems) == 1 and "Broken.pdf" in problems[0]


# ============================================================================
# GROUP 8: tables
# A table is found by PyMuPDF and becomes one table block: the first row is the header.
# ============================================================================


class FakeTable:
    """Stands in for a PyMuPDF table: extract() gives the rows as lists of cell texts."""

    def __init__(self, rows):
        self.rows = rows

    def extract(self):
        return self.rows


def make_table_pdf(path, cells, before=None, after=None):
    """Make a one-page PDF with a drawn grid table, and optional text above and below it."""
    document = pymupdf.open()
    page = document.new_page()
    if before:
        page.insert_text((72, 80), before, fontsize=10, fontname="helv")
    xs = [72 + 128 * c for c in range(len(cells[0]) + 1)]
    ys = [100 + 20 * r for r in range(len(cells) + 1)]
    for r, row in enumerate(cells):
        for c, text in enumerate(row):
            page.draw_rect(pymupdf.Rect(xs[c], ys[r], xs[c + 1], ys[r + 1]), color=(0, 0, 0), width=0.8)
            page.insert_text((xs[c] + 4, ys[r] + 14), text, fontsize=10, fontname="helv")
    if after:
        page.insert_text((72, ys[-1] + 40), after, fontsize=10, fontname="helv")
    document.save(path)
    document.close()


# The first row is the header, the others are the rows.
def test_a_table_has_its_first_row_as_header():
    table = parser.read_table(FakeTable([["Model", "Price"], ["A1", "10"], ["B2", "20"]]))
    assert table == {"type": "table", "header": ["Model", "Price"], "rows": [["A1", "10"], ["B2", "20"]]}


# A row with no text at all is dropped, and an empty cell (None) becomes "".
def test_empty_rows_are_dropped_and_missing_cells_are_empty():
    table = parser.read_table(FakeTable([["Model", "Price"], [None, None], ["A1", None]]))
    assert table["rows"] == [["A1", ""]]


# Text that wraps inside a cell comes back with line breaks; the lines are joined with a space.
def test_lines_inside_a_cell_are_joined():
    table = parser.read_table(FakeTable([["Model", "Price"], ["Long\nname", "10"]]))
    assert table["rows"] == [["Long name", "10"]]


# A header that wraps over two lines comes back as two rows; they are joined into one header.
def test_a_header_split_over_two_rows_is_joined():
    table = parser.read_table(FakeTable([["Engine", ""], ["size", "Price"], ["1.2 L", "10"], ["1.5 L", "12"]]))
    assert table["header"] == ["Engine size", "Price"]
    assert table["rows"] == [["1.2 L", "10"], ["1.5 L", "12"]]


# A row whose first cell is empty is the rest of the row above (a wrapped cell): the two are joined.
def test_a_row_with_an_empty_first_cell_continues_the_row_above():
    table = parser.read_table(FakeTable([["Model", "Notes"], ["A1", "Fast and"], ["", "quiet"], ["B2", "Cheap"]]))
    assert table["rows"] == [["A1", "Fast and quiet"], ["B2", "Cheap"]]


# In a real PDF, the table becomes one table block in its place, and its text is not repeated as paragraphs.
def test_a_table_in_a_pdf_is_one_block_between_the_text_around_it(tmp_path):
    path = tmp_path / "table.pdf"
    make_table_pdf(path, [["Model", "Price"], ["A1", "10"], ["B2", "20"]], before="Prices", after="After the table.")
    content, _ = parser.parse_pdf_file(path)
    blocks = content["blocks"]
    assert [b["type"] for b in blocks] == ["paragraph", "table", "paragraph"]
    assert blocks[1]["header"] == ["Model", "Price"]
    assert blocks[1]["rows"] == [["A1", "10"], ["B2", "20"]]
    assert "A1" not in blocks[0]["text"] + blocks[2]["text"]


# ============================================================================
# GROUP 9: other things on the page
# ============================================================================


# A picture carries no text, so it adds no block.
def test_a_picture_is_skipped(tmp_path):
    path = tmp_path / "picture.pdf"
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 80), "Before the picture.", fontsize=10, fontname="helv")
    picture = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 8, 8))
    picture.clear_with(200)
    page.insert_image(pymupdf.Rect(72, 100, 120, 148), pixmap=picture)
    page.insert_text((72, 200), "After the picture.", fontsize=10, fontname="helv")
    document.save(path)
    document.close()
    content, _ = parser.parse_pdf_file(path)
    assert [b["text"] for b in content["blocks"]] == ["Before the picture.", "After the picture."]


# A paragraph line followed by a numbered line: the paragraph closes and the list starts.
def test_a_numbered_item_after_a_paragraph_starts_a_new_list():
    pieces = parser.read_items([line("Steps to follow:"), line("1. Open the door")])
    assert pieces[0] == {"type": "paragraph", "text": "Steps to follow:"}
    assert pieces[1]["type"] == "list" and pieces[1]["ordered"] is True
    assert pieces[1]["items"][0]["text"] == "Open the door"


# main() reads the three folders from the config, runs, and prints a summary.
def test_main_reads_the_config_and_prints_a_summary(tmp_path, monkeypatch, capsys):
    dataset, registry, parsed = make_corpus(tmp_path)
    settings = {"paths": {"dataset_dir": str(dataset), "registry_dir": str(registry), "parsed_dir": str(parsed)}}
    monkeypatch.setattr(runner, "load_config", lambda: settings)
    code = runner.main()

    assert code == 0
    assert "parsed 1, problems 0" in capsys.readouterr().out


def test_a_text_block_with_only_spaces_is_skipped():
    class StandInPage:
        """Looks like a PyMuPDF page with no tables: a block with only spaces, then a real line."""

        number = 0
        rect = SimpleNamespace(height=800)

        def find_tables(self):
            return SimpleNamespace(tables=[])

        def get_text(self, kind, sort=False):
            def block(top, text):
                box = (72, top, 300, top + 10)
                return {"type": 0, "bbox": box, "lines": [{"bbox": box, "spans": [{"text": text, "flags": 0}]}]}
            return {"blocks": [block(50, "   "), block(100, "Real text.")]}

    blocks, next_heading = parser.read_page(StandInPage(), [], 0)
    assert [block["text"] for block in blocks] == ["Real text."] and next_heading == 0
