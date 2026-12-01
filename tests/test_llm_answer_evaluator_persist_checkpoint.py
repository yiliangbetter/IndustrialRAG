"""One-question checkpoint written by persist_single_evaluation.

In-memory replacement and a save of an already-updated list are covered
elsewhere. These tests lock the composition used after each QA score: drop
every prior row for that question and method, keep other methods, and replace
the on-disk checkpoint with that list.
"""

import importlib.util
import json
import logging
import sys
import types
from pathlib import Path


def _install_import_stubs():
    """Let the evaluator module load without pandas, LightRAG, or dotenv."""
    saved = {name: sys.modules.get(name) for name in _STUB_NAMES}

    pandas_mod = types.ModuleType("pandas")

    class _DataFrame:
        def __init__(self, data):
            self.data = data

        def to_csv(self, path, index=False, encoding="utf-8"):
            Path(path).write_text("", encoding=encoding)

    pandas_mod.DataFrame = _DataFrame

    lightrag_mod = types.ModuleType("lightrag")
    llm_mod = types.ModuleType("lightrag.llm")
    openai_mod = types.ModuleType("lightrag.llm.openai")

    def openai_complete_if_cache(*args, **kwargs):
        raise AssertionError("persisting a score must not call the LLM")

    openai_mod.openai_complete_if_cache = openai_complete_if_cache
    llm_mod.openai = openai_mod
    lightrag_mod.llm = llm_mod

    dotenv_mod = types.ModuleType("dotenv")

    def load_dotenv(*args, **kwargs):
        return False

    dotenv_mod.load_dotenv = load_dotenv

    sys.modules["pandas"] = pandas_mod
    sys.modules["lightrag"] = lightrag_mod
    sys.modules["lightrag.llm"] = llm_mod
    sys.modules["lightrag.llm.openai"] = openai_mod
    sys.modules["dotenv"] = dotenv_mod
    return saved


def _restore_import_stubs(saved):
    for name, module in saved.items():
        if module is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = module


_STUB_NAMES = (
    "pandas",
    "lightrag",
    "lightrag.llm",
    "lightrag.llm.openai",
    "dotenv",
)


def _load_evaluator():
    saved = _install_import_stubs()
    try:
        path = (
            Path(__file__).resolve().parents[1]
            / "reproduce"
            / "llm_answer_evaluator.py"
        )
        spec = importlib.util.spec_from_file_location(
            "llm_answer_evaluator_persist_checkpoint_1201", path
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        _restore_import_stubs(saved)


EVAL = _load_evaluator()

_CAPTURED = {}


class _SummaryFrame:
    def __init__(self, rows):
        _CAPTURED["rows"] = rows

    def to_csv(self, path, index=False, encoding="utf-8"):
        _CAPTURED["csv"] = {
            "path": path,
            "index": index,
            "encoding": encoding,
        }
        Path(path).write_text("summary", encoding=encoding)


EVAL.pd.DataFrame = _SummaryFrame


def _evaluator(output_dir):
    evaluator = EVAL.LLMAnswerEvaluator.__new__(EVAL.LLMAnswerEvaluator)
    evaluator.config = types.SimpleNamespace(output_dir=str(output_dir))
    evaluator.evaluation_results = []
    evaluator.existing_evaluations = {}
    evaluator.logger = logging.getLogger("llm_evaluator_persist_checkpoint_1201")
    return evaluator


def _results_path(output_dir):
    return Path(output_dir) / "llm_evaluation_results.json"


def _summary_path(output_dir):
    return Path(output_dir) / "llm_evaluation_summary.csv"


def _row(question, method, generated_answer, accuracy, success):
    return {
        "doc_id": "housing-manual.pdf",
        "question": question,
        "method": method,
        "success": success,
        "accuracy": accuracy,
        "expected_answer": "40 Nm" if "torque" in question else "0.10 mm",
        "generated_answer": generated_answer,
    }


def test_persist_replaces_duplicate_scores_and_rewrites_the_checkpoint(tmp_path):
    clearance = _row(
        "What is the bearing clearance?",
        "hybrid",
        "0.10 mm",
        0,
        True,
    )
    failed_torque = _row(
        "What torque is specified?",
        "hybrid",
        "do not resume",
        None,
        False,
    )
    mix_torque = _row(
        "What torque is specified?",
        "mix",
        "40 Nm",
        1,
        True,
    )
    duplicate_failed = _row(
        "What torque is specified?",
        "hybrid",
        "also drop",
        None,
        False,
    )
    replacement = _row(
        "What torque is specified?",
        "hybrid",
        "40 Nm",
        0,
        True,
    )

    evaluator = _evaluator(tmp_path)
    evaluator.evaluation_results = [
        clearance,
        failed_torque,
        mix_torque,
        duplicate_failed,
    ]
    _results_path(tmp_path).write_text("stale-scores", encoding="utf-8")
    _summary_path(tmp_path).write_text("stale-summary", encoding="utf-8")

    evaluator.persist_single_evaluation(replacement)

    assert evaluator.evaluation_results == [clearance, mix_torque, replacement]
    assert evaluator.evaluation_results[0] is clearance
    assert evaluator.evaluation_results[1] is mix_torque
    assert evaluator.evaluation_results[2] is replacement

    stored = json.loads(_results_path(tmp_path).read_text(encoding="utf-8"))
    assert stored == [clearance, mix_torque, replacement]
    assert stored[0]["accuracy"] == 0
    assert stored[2]["accuracy"] == 0
    assert stored[2]["generated_answer"] == "40 Nm"
    assert [row["generated_answer"] for row in stored] == [
        "0.10 mm",
        "40 Nm",
        "40 Nm",
    ]
    assert "do not resume" not in _results_path(tmp_path).read_text(encoding="utf-8")
    assert "also drop" not in _results_path(tmp_path).read_text(encoding="utf-8")
    assert "stale-scores" not in _results_path(tmp_path).read_text(encoding="utf-8")
    assert not _results_path(tmp_path).with_suffix(".json.tmp").exists()
    assert not Path(str(_summary_path(tmp_path)) + ".tmp").exists()
    assert _summary_path(tmp_path).read_text(encoding="utf-8") == "summary"
    assert _CAPTURED["csv"]["path"] == str(_summary_path(tmp_path)) + ".tmp"
    assert _CAPTURED["csv"]["index"] is False
    assert _CAPTURED["csv"]["encoding"] == "utf-8"
    assert [
        (row["method"], row["generated_answer"], row["accuracy"])
        for row in _CAPTURED["rows"]
    ] == [
        ("hybrid", "0.10 mm", 0),
        ("mix", "40 Nm", 1),
        ("hybrid", "40 Nm", 0),
    ]

    revised = _row(
        "What torque is specified?",
        "hybrid",
        "42 Nm",
        0,
        True,
    )
    evaluator.persist_single_evaluation(revised)

    assert evaluator.evaluation_results == [clearance, mix_torque, revised]
    assert evaluator.evaluation_results[0] is clearance
    assert evaluator.evaluation_results[1] is mix_torque
    stored = json.loads(_results_path(tmp_path).read_text(encoding="utf-8"))
    assert stored == [clearance, mix_torque, revised]
    assert [row["generated_answer"] for row in stored].count("40 Nm") == 1
    assert stored[2]["generated_answer"] == "42 Nm"
    assert stored[2]["accuracy"] == 0
    assert len(stored) == 3
    assert [
        (row["method"], row["generated_answer"], row["accuracy"])
        for row in _CAPTURED["rows"]
    ] == [
        ("hybrid", "0.10 mm", 0),
        ("mix", "40 Nm", 1),
        ("hybrid", "42 Nm", 0),
    ]
