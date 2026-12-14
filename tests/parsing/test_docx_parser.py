"""Tests for the DOCX parser (src/parsing/docx/docx_parser.py) and its runner (docx_runner.py).

The tests make small DOCX files in a temporary folder with python-docx and parse them from start to
end, so they never touch the real data. Tests are grouped by the rule they protect, and each group
and each test has a plain-English comment.
"""

import json

import docx
from docx.enum.style import WD_STYLE_TYPE

from src.parsing.docx import docx_parser as parser
from src.parsing.docx import docx_runner as runner


# ---- helpers used by the tests ---------------------------------------------


def make_docx(path, build):
    """Make a DOCX file. `build` is a function that gets the empty document and fills it."""
    document = docx.Document()
    build(document)
    document.save(path)


def parse(tmp_path, build):
    """Make a DOCX with `build` and parse it. Returns the nested content."""
    path = tmp_path / "doc.docx"
    make_docx(path, build)
    return parser.parse_docx_file(path)


# ============================================================================
# GROUP 1: headings and nesting
# ============================================================================


def test_headings_make_nested_sections_with_their_levels(tmp_path):
    def build(d):
        d.add_heading("Title", 1)
        d.add_heading("Overview", 2)
        d.add_paragraph("Some text.")
        d.add_heading("Specs", 2)
        d.add_heading("Engine", 3)

    title = parse(tmp_path, build)["sections"][0]
    assert (title["title"], title["level"]) == ("Title", 1)
    assert [s["title"] for s in title["sections"]] == ["Overview", "Specs"]
    assert title["sections"][0]["blocks"][0]["text"] == "Some text."
    assert title["sections"][1]["sections"][0]["title"] == "Engine"


def test_text_before_the_first_heading_is_in_the_top_section(tmp_path):
    content = parse(tmp_path, lambda d: (d.add_paragraph("Intro."), d.add_heading("Title", 1)))
    assert [b["text"] for b in content["blocks"]] == ["Intro."]


def test_location_holds_the_position_and_the_heading_above(tmp_path):
    def build(d):
        d.add_heading("Title", 1)
        d.add_paragraph("Text.")

    title = parse(tmp_path, build)["sections"][0]
    assert title["location"] == {"position": 1}
    assert title["blocks"][0]["location"] == {"position": 2, "heading": "Title"}


# ============================================================================
# GROUP 2: paragraphs and quotes
# ============================================================================


def test_an_empty_paragraph_is_dropped(tmp_path):
    content = parse(tmp_path, lambda d: (d.add_paragraph("One."), d.add_paragraph(""), d.add_paragraph("Two.")))
    assert [b["text"] for b in content["blocks"]] == ["One.", "Two."]


def test_spaces_are_squeezed_and_a_non_breaking_space_is_a_space(tmp_path):
    content = parse(tmp_path, lambda d: d.add_paragraph("Pvt. Ltd.   India"))
    assert content["blocks"][0]["text"] == "Pvt. Ltd. India"


def test_a_block_text_paragraph_is_a_quote(tmp_path):
    def build(d):
        # The empty Word template has no "Block Text" style (the dataset files do), so we add it.
        d.styles.add_style("Block Text", WD_STYLE_TYPE.PARAGRAPH)
        d.add_paragraph("Be careful.", style="Block Text")

    content = parse(tmp_path, build)
    assert content["blocks"][0]["type"] == "quote"


# ============================================================================
# GROUP 3: lists
# ============================================================================


def test_bullet_items_make_one_bullet_list(tmp_path):
    content = parse(tmp_path, lambda d: [d.add_paragraph(t, style="List Bullet") for t in ("Seats: 5", "Boot: 480 L")])
    block = content["blocks"][0]
    assert (block["type"], block["ordered"]) == ("list", False)
    assert [(i["text"], i["depth"]) for i in block["items"]] == [("Seats: 5", 0), ("Boot: 480 L", 0)]


def test_numbered_items_make_an_ordered_list(tmp_path):
    content = parse(tmp_path, lambda d: [d.add_paragraph(t, style="List Number") for t in ("Park", "Lock")])
    assert content["blocks"][0]["ordered"] is True


def test_a_deeper_item_has_a_deeper_depth_and_stays_in_the_list(tmp_path):
    def build(d):
        d.add_paragraph("Dimensions:", style="List Bullet")
        d.add_paragraph("Length: 4,650 mm", style="List Bullet 2")

    block = parse(tmp_path, build)["blocks"][0]
    assert [i["depth"] for i in block["items"]] == [0, 1]


def test_an_empty_paragraph_between_two_lists_keeps_them_apart(tmp_path):
    def build(d):
        d.add_paragraph("A", style="List Bullet")
        d.add_paragraph("")
        d.add_paragraph("B", style="List Bullet")

    assert [b["type"] for b in parse(tmp_path, build)["blocks"]] == ["list", "list"]


# ============================================================================
# GROUP 4: tables and links
# ============================================================================


def test_a_table_has_its_first_row_as_header(tmp_path):
    def build(d):
        table = d.add_table(rows=3, cols=2)
        for r, row in enumerate([["Model", "Price"], ["Edge", "10"], ["Aero", "12"]]):
            for c, text in enumerate(row):
                table.cell(r, c).text = text

    block = parse(tmp_path, build)["blocks"][0]
    assert block["type"] == "table"
    assert block["header"] == ["Model", "Price"]
    assert block["rows"] == [["Edge", "10"], ["Aero", "12"]]


def test_a_link_keeps_its_address(tmp_path):
    def build(d):
        paragraph = d.add_paragraph("Write to ")
        # python-docx has no call for a link, so we add the link in the XML by hand.
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn

        rel = d.part.relate_to("mailto:info@acme.com", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True)
        link = OxmlElement("w:hyperlink")
        link.set(qn("r:id"), rel)
        run = OxmlElement("w:r")
        text = OxmlElement("w:t")
        text.text = "info@acme.com"
        run.append(text)
        link.append(run)
        paragraph._p.append(link)

    assert parse(tmp_path, build)["blocks"][0]["text"] == "Write to info@acme.com (mailto:info@acme.com)"


# ============================================================================
# GROUP 5: the runner
# It reads the registry, parses each listed DOCX and saves one JSON file per document.
# ============================================================================


def make_corpus(tmp_path):
    """A tiny dataset with one DOCX for the company "Acme", and its registry."""
    dataset, registry, parsed = tmp_path / "dataset", tmp_path / "registry", tmp_path / "parsed"
    (dataset / "Acme" / "docx").mkdir(parents=True)
    make_docx(dataset / "Acme" / "docx" / "Guide.docx", lambda d: (d.add_heading("Guide", 1), d.add_paragraph("Some text.")))
    (registry / "Acme" / "docx").mkdir(parents=True)
    record = {"doc_id": "abc", "doc_key": ["guide"], "path": "Acme/docx/Guide.docx"}
    (registry / "Acme" / "docx" / "registry.jsonl").write_text(json.dumps(record) + "\n")
    return dataset, registry, parsed


def test_the_runner_saves_one_json_file_per_docx(tmp_path):
    dataset, registry, parsed = make_corpus(tmp_path)
    saved, problems = runner.run(dataset, registry, parsed)
    assert problems == []
    assert [path for path, _ in saved] == [parsed / "Acme" / "docx" / "guide.json"]
    document = json.loads(saved[0][0].read_text(encoding="utf-8"))
    assert (document["format"], document["doc_id"]) == ("docx", "abc")
    assert document["content"]["sections"][0]["title"] == "Guide"


def test_a_docx_that_cannot_be_read_is_reported_and_the_run_goes_on(tmp_path):
    dataset, registry, parsed = make_corpus(tmp_path)
    (dataset / "Acme" / "docx" / "Broken.docx").write_bytes(b"this is not a docx")
    registry_file = registry / "Acme" / "docx" / "registry.jsonl"
    broken = {"doc_id": "def", "doc_key": ["broken"], "path": "Acme/docx/Broken.docx"}
    registry_file.write_text(registry_file.read_text() + json.dumps(broken) + "\n")
    saved, problems = runner.run(dataset, registry, parsed)
    assert len(saved) == 1
    assert len(problems) == 1 and "Broken.docx" in problems[0]


# ============================================================================
# GROUP 6: lists numbered by Word itself
# Besides the "List Bullet" / "List Number" styles, Word can number a paragraph directly
# (a numPr element on the paragraph). The list format then comes from the numbering part.
# ============================================================================


def number_paragraph(paragraph, number_id, level):
    """Give a paragraph Word's own numbering: list `number_id`, at `level` (0 is the top)."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    numbering = OxmlElement("w:numPr")
    level_element = OxmlElement("w:ilvl")
    level_element.set(qn("w:val"), str(level))
    id_element = OxmlElement("w:numId")
    id_element.set(qn("w:val"), str(number_id))
    numbering.append(level_element)
    numbering.append(id_element)
    paragraph._p.get_or_add_pPr().append(numbering)


def first_list_id(document, wanted_format):
    """The id of a list in the document's numbering part whose top level has `wanted_format`."""
    for (number_id, level), fmt in parser.list_formats(document).items():
        if level == "0" and (fmt == "bullet") == (wanted_format == "bullet"):
            return number_id
    raise AssertionError("the default template has no such list")


# A paragraph numbered by Word with a number format is an ordered list item, at its level's depth.
def test_word_numbering_with_numbers_is_an_ordered_list_at_its_depth(tmp_path):
    def build(d):
        number_id = first_list_id(d, "decimal")
        number_paragraph(d.add_paragraph("First step"), number_id, 0)
        number_paragraph(d.add_paragraph("A detail"), number_id, 1)

    block = parse(tmp_path, build)["blocks"][0]
    assert block["type"] == "list" and block["ordered"] is True
    assert [(i["text"], i["depth"]) for i in block["items"]] == [("First step", 0), ("A detail", 1)]


# A paragraph numbered by Word with a bullet format is a bullet list item.
def test_word_numbering_with_bullets_is_a_bullet_list(tmp_path):
    def build(d):
        number_paragraph(d.add_paragraph("A point"), first_list_id(d, "bullet"), 0)

    block = parse(tmp_path, build)["blocks"][0]
    assert block["type"] == "list" and block["ordered"] is False


# A file without a numbering part has no list formats (and does not crash).
def test_a_file_without_lists_has_no_list_formats():
    from types import SimpleNamespace

    document = SimpleNamespace(part=SimpleNamespace(numbering_part=None))
    assert parser.list_formats(document) == {}


# main() reads the three folders from the config, runs, and prints a summary.
def test_main_reads_the_config_and_prints_a_summary(tmp_path, monkeypatch, capsys):
    dataset, registry, parsed = make_corpus(tmp_path)
    settings = {"paths": {"dataset_dir": str(dataset), "registry_dir": str(registry), "parsed_dir": str(parsed)}}
    monkeypatch.setattr(runner, "load_config", lambda: settings)
    code = runner.main()

    assert code == 0
    assert "parsed 1, problems 0" in capsys.readouterr().out
