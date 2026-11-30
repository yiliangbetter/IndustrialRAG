"""Resume state loaded from llm_evaluation_results.json.

The in-memory index is what decides whether a question is scored again after
a restart. These tests load that file and do not call the LLM.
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
        raise AssertionError("loading saved scores must not call the LLM")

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
            "llm_answer_evaluator_resume_load_1130", path
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        _restore_import_stubs(saved)


EVAL = _load_evaluator()


def _evaluator(output_dir):
    evaluator = EVAL.LLMAnswerEvaluator.__new__(EVAL.LLMAnswerEvaluator)
    evaluator.config = types.SimpleNamespace(output_dir=str(output_dir))
    evaluator.evaluation_results = []
    evaluator.existing_evaluations = {}
    evaluator.logger = logging.getLogger("llm_evaluator_resume_load_1130")
    return evaluator


def _results_path(output_dir):
    return Path(output_dir) / "llm_evaluation_results.json"


def _write_results(output_dir, payload):
    _results_path(output_dir).write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )


def _preseed(evaluator):
    stale = {
        "doc_id": "stale.pdf",
        "question": "Which seal kit?",
        "method": "hybrid",
        "success": True,
        "accuracy": 1,
    }
    evaluator.evaluation_results = [stale]
    evaluator.existing_evaluations = {("stale.pdf", "Which seal kit?", "hybrid"): stale}


def test_loaded_scores_keep_zero_and_let_the_later_duplicate_win(tmp_path):
    clearance = {
        "doc_id": "housing-manual.pdf",
        "question": "What is the bearing clearance?",
        "method": "hybrid",
        "success": True,
        "accuracy": 0,
        "generated_answer": "0.10 mm",
    }
    torque_first = {
        "doc_id": "housing-manual.pdf",
        "question": "What torque is specified?",
        "method": "hybrid",
        "success": True,
        "accuracy": 1,
        "generated_answer": "40 Nm",
    }
    torque_later = {
        "doc_id": "housing-manual.pdf",
        "question": "What torque is specified?",
        "method": "hybrid",
        "success": False,
        "accuracy": None,
        "generated_answer": "do not resume",
    }
    torque_question = "扭矩是多少？"
    omitted_method = {
        "doc_id": "seal.pdf",
        "question": torque_question,
        "success": True,
        "accuracy": 0,
    }
    null_method = {
        "doc_id": "gasket.pdf",
        "question": "Which gasket?",
        "method": None,
        "success": True,
        "accuracy": 1,
    }
    rows = [clearance, torque_first, torque_later, omitted_method, null_method]
    _write_results(tmp_path, rows)

    evaluator = _evaluator(tmp_path)
    evaluator.load_existing_evaluations()

    assert evaluator.evaluation_results == rows
    assert (
        evaluator.existing_evaluations[
            ("housing-manual.pdf", "What is the bearing clearance?", "hybrid")
        ]
        is evaluator.evaluation_results[0]
    )
    assert (
        evaluator.existing_evaluations[
            ("housing-manual.pdf", "What torque is specified?", "hybrid")
        ]
        is evaluator.evaluation_results[2]
    )
    assert evaluator.is_evaluation_completed(
        "housing-manual.pdf", "What is the bearing clearance?", "hybrid"
    )
    assert not evaluator.is_evaluation_completed(
        "housing-manual.pdf", "What is the bearing clearance?", "naive"
    )
    assert (
        evaluator.get_existing_evaluation(
            "housing-manual.pdf", "What is the bearing clearance?", "hybrid"
        )["generated_answer"]
        == "0.10 mm"
    )

    assert not evaluator.is_evaluation_completed(
        "housing-manual.pdf", "What torque is specified?", "hybrid"
    )
    assert (
        evaluator.get_existing_evaluation(
            "housing-manual.pdf", "What torque is specified?", "hybrid"
        )["generated_answer"]
        == "do not resume"
    )

    assert evaluator.is_evaluation_completed("seal.pdf", torque_question, "")
    assert not evaluator.is_evaluation_completed("seal.pdf", torque_question, "qa")
    assert (
        evaluator.existing_evaluations[("seal.pdf", torque_question, "")]
        is evaluator.evaluation_results[3]
    )
    assert evaluator.evaluation_results[3]["question"] == torque_question

    assert evaluator.is_evaluation_completed("gasket.pdf", "Which gasket?", None)
    assert not evaluator.is_evaluation_completed("gasket.pdf", "Which gasket?", "")


def test_invalid_json_clears_preseeded_resume_state(tmp_path):
    _results_path(tmp_path).write_text("{", encoding="utf-8")
    evaluator = _evaluator(tmp_path)
    _preseed(evaluator)

    evaluator.load_existing_evaluations()

    assert evaluator.evaluation_results == []
    assert evaluator.existing_evaluations == {}


def test_missing_question_discards_the_row_indexed_before_it(tmp_path):
    valid = {
        "doc_id": "housing-manual.pdf",
        "question": "What is the bearing clearance?",
        "method": "hybrid",
        "success": True,
        "accuracy": 0,
    }
    _write_results(
        tmp_path,
        [valid, {"doc_id": "housing-manual.pdf", "method": "hybrid", "accuracy": 1}],
    )
    evaluator = _evaluator(tmp_path)
    _preseed(evaluator)

    evaluator.load_existing_evaluations()

    assert evaluator.evaluation_results == []
    assert evaluator.existing_evaluations == {}
    assert not evaluator.is_evaluation_completed(
        "housing-manual.pdf", "What is the bearing clearance?", "hybrid"
    )
