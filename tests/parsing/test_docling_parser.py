"""Tests for the PDF parser that uses Docling (src/parsing/pdf/docling_parser.py)
and its runner (src/parsing/pdf/docling_runner.py).

Docling itself is a slow model, so most tests give ``read_blocks`` small stand-ins for the pieces
Docling returns (a label, a text, a place on the page) and check what comes out. Two tests run the
real Docling on a tiny generated PDF, so the parts are also checked together. Tests are grouped by
the rule they protect, and each group and each test has a plain-English comment.
"""

import json
from types import SimpleNamespace

import pymupdf

from src.parsing.pdf import docling_parser as parser
from src.parsing.pdf import docling_runner as runner


# ---- helpers used by the tests ---------------------------------------------


def piece(label, text, top=100.0, left=134.0, page=1, orig=None, enumerated=None):
    """A stand-in for one piece Docling returns. A line is 10 points high, `top` is its top."""
    box = SimpleNamespace(l=left, t=top, b=top + 10)
    return SimpleNamespace(label=label, text=text, orig=orig or text, enumerated=enumerated,
                           prov=[SimpleNamespace(page_no=page, bbox=box)])


def table_piece(grid, page=1):
    """A stand-in for a Docling table. `grid` is a list of rows; a row is a list of (text, is_header)."""
    rows = [[SimpleNamespace(text=text, column_header=head) for text, head in row] for row in grid]
    return SimpleNamespace(label="table", data=SimpleNamespace(grid=rows),
                           prov=[SimpleNamespace(page_no=page, bbox=SimpleNamespace(l=0, t=0, b=0))])


def document_of(*pieces):
    """A stand-in for the Docling document: it hands out the pieces in order."""
    return SimpleNamespace(iterate_items=lambda: [(p, 0) for p in pieces])


def blocks_of(*pieces, outline=(), bold=()):
    """Run read_blocks on the pieces. Returns the blocks."""
    return parser.read_blocks(document_of(*pieces), list(outline), set(bold))[0]


# ============================================================================
# GROUP 1: headings
# The outline of the PDF decides which pieces are headings.
# ============================================================================


def test_a_piece_that_is_in_the_outline_is_a_heading_with_its_level():
    blocks = blocks_of(piece("section_header", "Overview"), outline=[[2, "Overview", 1]])
    assert blocks == [{"type": "heading", "level": 2, "text": "Overview", "page": 1}]


def test_the_heading_takes_the_text_of_the_outline():
    # The outline spells the title as the author did (an en dash here), the piece may not.
    blocks = blocks_of(piece("section_header", "Aero - Overview"), outline=[[1, "Aero – Overview", 1]])
    assert blocks[0]["text"] == "Aero – Overview"


def test_a_heading_that_Docling_called_text_is_still_a_heading():
    blocks = blocks_of(piece("text", "Need Help?"), outline=[[2, "Need Help?", 1]])
    assert blocks[0]["type"] == "heading"


def test_docling_drops_the_number_of_a_heading_and_it_still_matches():
    blocks = blocks_of(piece("section_header", "Cautions When Closing"), outline=[[3, "3. Cautions When Closing", 1]])
    assert blocks[0]["type"] == "heading" and blocks[0]["text"] == "3. Cautions When Closing"


def test_a_lost_heading_does_not_stop_the_ones_after_it():
    # The outline has "A" then "B", but "A" never came out. "B" is still found.
    blocks = blocks_of(piece("section_header", "B"), outline=[[2, "A", 1], [2, "B", 1]])
    assert blocks[0]["type"] == "heading"


def test_a_header_that_is_not_in_the_outline_is_text():
    # "Description:" is a label, not a heading, even when Docling calls it a header.
    blocks = blocks_of(piece("section_header", "Description:"), outline=[[1, "Title", 1]])
    assert [b["type"] for b in blocks] == ["paragraph"]


def test_a_bold_header_that_is_not_in_the_outline_is_a_deeper_heading():
    pieces = [piece("section_header", "Title"), piece("section_header", "X Variant Exclusive:")]
    blocks = blocks_of(*pieces, outline=[[1, "Title", 1]], bold=["xvariantexclusive"])
    assert (blocks[1]["type"], blocks[1]["level"]) == ("heading", 2)


# ============================================================================
# GROUP 2: lists
# ============================================================================


def test_a_list_item_is_a_list_with_its_place_from_the_left():
    blocks = blocks_of(piece("list_item", "Class: Sedan", left=146, enumerated=False))
    assert blocks == [{"type": "list", "ordered": False, "items": [{"text": "Class: Sedan", "x": 146}], "page": 1}]


def test_an_enumerated_list_item_is_ordered():
    assert blocks_of(piece("list_item", "Park safely", enumerated=True))[0]["ordered"] is True


def test_a_numbered_line_that_Docling_called_a_header_is_an_ordered_list_item():
    # "1. Leopold Cafe" is a numbered item, not a heading. Docling dropped the number in `text`, not in `orig`.
    blocks = blocks_of(piece("section_header", "Leopold Cafe", orig="1. Leopold Cafe"))
    assert (blocks[0]["type"], blocks[0]["ordered"]) == ("list", True)
    assert blocks[0]["items"][0]["text"] == "Leopold Cafe"


def test_text_further_right_than_a_list_item_is_the_rest_of_that_item():
    pieces = [piece("list_item", "Leopold Cafe", top=100, left=146, enumerated=True),
              piece("text", "Colaba Causeway, Mumbai", top=120, left=159)]
    blocks = blocks_of(*pieces)
    assert len(blocks) == 1
    assert blocks[0]["items"][0]["text"] == "Leopold Cafe Colaba Causeway, Mumbai"


def test_text_at_the_left_after_a_list_is_a_paragraph():
    pieces = [piece("list_item", "Item", top=100, left=146), piece("text", "A new paragraph.", top=140, left=134)]
    assert [b["type"] for b in blocks_of(*pieces)] == ["list", "paragraph"]


# ============================================================================
# GROUP 3: paragraphs
# ============================================================================


def test_lines_right_under_each_other_are_one_paragraph():
    # The second line starts 2 points under the first one ends: no blank line between them.
    pieces = [piece("text", "Credit Hours: 3", top=100), piece("text", "Prerequisites: None", top=112)]
    assert [b["text"] for b in blocks_of(*pieces)] == ["Credit Hours: 3 Prerequisites: None"]


def test_a_blank_line_between_two_texts_makes_two_paragraphs():
    pieces = [piece("text", "First.", top=100), piece("text", "Second.", top=140)]
    assert len(blocks_of(*pieces)) == 2


def test_a_page_footer_and_a_footnote_are_dropped():
    pieces = [piece("text", "Hello there."), piece("page_footer", "1", top=780), piece("footnote", "a note", top=300)]
    assert [b["text"] for b in blocks_of(*pieces)] == ["Hello there."]


def test_odd_characters_are_cleaned():
    assert blocks_of(piece("text", "Price ￿ 5"))[0]["text"] == "Price ₹ 5"


# ============================================================================
# GROUP 4: tables
# ============================================================================


def test_a_table_has_the_header_cells_as_header_and_the_other_rows_as_rows():
    grid = [[("Model", True), ("Price", True)], [("Edge", False), ("10", False)], [("Aero", False), ("12", False)]]
    table = blocks_of(table_piece(grid))[0]
    assert table["header"] == ["Model", "Price"]
    assert table["rows"] == [["Edge", "10"], ["Aero", "12"]]


def test_a_header_that_wraps_over_two_rows_is_joined():
    grid = [[("Fuel", True), ("Boot", True)], [("Type", True), ("Space", True)], [("Petrol", False), ("480", False)]]
    table = blocks_of(table_piece(grid))[0]
    assert table["header"] == ["Fuel Type", "Boot Space"]
    assert table["rows"] == [["Petrol", "480"]]


def test_a_table_that_repeats_its_header_on_the_next_page_is_one_table():
    grid1 = [[("A", True), ("B", True)], [("1", False), ("2", False)]]
    grid2 = [[("A", True), ("B", True)], [("3", False), ("4", False)]]
    pieces = [table_piece(grid1, page=1), table_piece(grid2, page=2)]
    blocks = parser.join_pieces(blocks_of(*pieces))
    assert len(blocks) == 1 and blocks[0]["rows"] == [["1", "2"], ["3", "4"]]


# ============================================================================
# GROUP 5: a whole PDF, with the real Docling
# These two tests load the Docling models, so they take a few seconds.
# ============================================================================


def make_pdf(path, lines, outline):
    """Make a one-page PDF. `lines` is a list of (x, y, text, bold); `outline` the bookmarks."""
    document = pymupdf.open()
    page = document.new_page()
    for x, y, text, bold in lines:
        page.insert_text((x, y), text, fontsize=12, fontname="hebo" if bold else "helv")
    document.set_toc(outline)
    document.save(path)
    document.close()


def test_a_pdf_is_parsed_into_headings_and_a_paragraph(tmp_path):
    pdf = tmp_path / "doc.pdf"
    make_pdf(pdf, [(72, 100, "Edge Sedan", True), (72, 140, "Overview", True),
                   (72, 165, "A sedan for the city, made for comfort and safety.", False)],
             outline=[[1, "Edge Sedan", 1], [2, "Overview", 1]])
    content, missed = parser.parse_pdf_file(pdf)
    assert missed == []
    title = content["sections"][0]
    assert (title["title"], title["level"]) == ("Edge Sedan", 1)
    overview = title["sections"][0]
    assert (overview["title"], overview["level"]) == ("Overview", 2)
    assert overview["blocks"][0]["text"].startswith("A sedan for the city")
    assert overview["blocks"][0]["location"] == {"page": 1, "heading": "Overview"}


def test_an_outline_entry_that_is_not_in_the_text_is_reported(tmp_path):
    pdf = tmp_path / "doc.pdf"
    make_pdf(pdf, [(72, 100, "Some text on a page.", False)], outline=[[1, "A heading that is not there", 1]])
    _, missed = parser.parse_pdf_file(pdf)
    assert missed == ["A heading that is not there"]


# ============================================================================
# GROUP 6: the runner
# It reads the registry, parses each listed PDF and saves one JSON file per document.
# The parser is replaced by a small one here, so these tests are fast.
# ============================================================================


def make_corpus(tmp_path):
    """A tiny dataset with two (empty) PDF files for the company "Acme", and its registry."""
    dataset, registry, parsed = tmp_path / "dataset", tmp_path / "registry", tmp_path / "parsed"
    (dataset / "Acme" / "pdf").mkdir(parents=True)
    (registry / "Acme" / "pdf").mkdir(parents=True)
    records = []
    for name in ("Guide", "Broken"):
        (dataset / "Acme" / "pdf" / f"{name}.pdf").write_bytes(b"x")
        records.append({"doc_id": name.lower(), "doc_key": [name.lower()], "path": f"Acme/pdf/{name}.pdf"})
    (registry / "Acme" / "pdf" / "registry.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    return dataset, registry, parsed


def fake_parse(path):
    """Stands in for parse_pdf_file: one section for Guide, an error for Broken."""
    if "Broken" in str(path):
        raise ValueError("cannot read")
    section = {"title": "Guide", "level": 1, "location": {"page": 1}, "blocks": [], "sections": []}
    return {"title": None, "level": 0, "location": None, "blocks": [], "sections": [section]}, []


def test_the_runner_saves_one_json_file_per_pdf_and_reports_a_bad_one(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "parse_pdf_file", fake_parse)
    dataset, registry, parsed = make_corpus(tmp_path)
    saved, problems = runner.run(dataset, registry, parsed)
    assert [path for path, _ in saved] == [parsed / "Acme" / "pdf" / "docling" / "guide.json"]
    assert len(problems) == 1 and "Broken.pdf" in problems[0]
    document = json.loads(saved[0][0].read_text(encoding="utf-8"))
    assert (document["format"], document["parser"], document["doc_id"]) == ("pdf", "docling", "guide")
    assert document["content"]["sections"][0]["title"] == "Guide"


# main() reads the three folders from the config, runs, and prints a summary.
def test_main_reads_the_config_and_prints_a_summary(tmp_path, monkeypatch, capsys):
    dataset, registry, parsed = make_corpus(tmp_path)
    settings = {"paths": {"dataset_dir": str(dataset), "registry_dir": str(registry), "parsed_dir": str(parsed)}}
    monkeypatch.setattr(runner, "load_config", lambda: settings)
    monkeypatch.setattr(runner, "parse_pdf_file", fake_parse)
    code = runner.main()

    assert code == 0
    assert "parsed 1, problems 1" in capsys.readouterr().out


def test_bold_titles_skip_pictures_and_keep_single_bold_lines():
    class StandInPage:
        """Looks like a PyMuPDF page: a picture, a bold title and a normal sentence."""

        def get_text(self, kind):
            return {"blocks": [
                {"type": 1},
                {"type": 0, "lines": [{"spans": [{"text": "Safety Notes", "flags": 16}]}]},
                {"type": 0, "lines": [{"spans": [{"text": "A normal sentence.", "flags": 0}]}]},
            ]}

    assert parser.bold_titles([StandInPage()]) == {parser.simple("Safety Notes")}


def test_a_piece_with_no_text_left_after_cleaning_is_skipped():
    blocks = blocks_of(piece("text", "   "), piece("text", "Real text."))
    assert [block["text"] for block in blocks] == ["Real text."]
