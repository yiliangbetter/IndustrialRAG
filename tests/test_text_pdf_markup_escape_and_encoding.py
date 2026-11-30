"""Plain-text PDF conversion must escape ReportLab markup and accept GBK bytes.

``.txt`` manuals are turned into PDFs before MinerU parsing. ReportLab treats
``<``, ``>``, and ``&`` as markup, so the converter escapes those characters
before building paragraphs. UTF-8 is tried first; GBK is the next encoding
for Chinese industrial manuals that are not valid UTF-8.
"""

import importlib.util
from pathlib import Path

import pytest

_MODULE_NAME = "parser_text_pdf_encoding_under_test"


def _load_parser_class():
    module_path = Path(__file__).resolve().parents[1] / "raganything" / "parser.py"
    spec = importlib.util.spec_from_file_location(_MODULE_NAME, module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.Parser


Parser = _load_parser_class()


def _capture_paragraphs(monkeypatch):
    from reportlab.platypus import Paragraph as RealParagraph

    captured: list[str] = []

    def spy(text, style):
        captured.append(text)
        return RealParagraph(text, style)

    monkeypatch.setattr("reportlab.platypus.Paragraph", spy)
    return captured


def test_plain_text_escapes_markup_before_reportlab_paragraph(tmp_path, monkeypatch):
    source = tmp_path / "torque-spec.txt"
    source.write_text("Torque < 40 Nm & gasket\n\nSeal > kit\n", encoding="utf-8")
    captured = _capture_paragraphs(monkeypatch)

    pdf_path = Parser.convert_text_to_pdf(source, output_dir=str(tmp_path / "out"))

    assert pdf_path == tmp_path / "out" / "torque-spec.pdf"
    assert pdf_path.read_bytes().startswith(b"%PDF")
    assert pdf_path.stat().st_size >= 100
    assert captured == [
        "Torque &lt; 40 Nm &amp; gasket",
        "Seal &gt; kit",
    ]


def test_plain_text_gbk_fallback_preserves_characters(tmp_path, monkeypatch):
    source = tmp_path / "bearing-clearance.txt"
    source.write_bytes("扭矩 40".encode("gbk"))
    captured = _capture_paragraphs(monkeypatch)

    pdf_path = Parser.convert_text_to_pdf(source, output_dir=str(tmp_path / "out"))

    assert pdf_path.name == "bearing-clearance.pdf"
    assert pdf_path.read_bytes().startswith(b"%PDF")
    assert captured == ["扭矩 40"]


def test_missing_text_file_raises_before_conversion(tmp_path):
    missing = tmp_path / "gone.txt"
    with pytest.raises(FileNotFoundError, match="does not exist"):
        Parser.convert_text_to_pdf(missing, output_dir=str(tmp_path / "out"))


def test_unsupported_text_suffix_raises_before_conversion(tmp_path):
    notes = tmp_path / "notes.csv"
    notes.write_text("bearing,40\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported text format"):
        Parser.convert_text_to_pdf(notes, output_dir=str(tmp_path / "out"))
