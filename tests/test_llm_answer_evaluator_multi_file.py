"""Multiple result files must all be scored.

``evaluate_multiple_results`` groups files as VLM or RAG. A second file of
the same type used to replace the first, so those questions never reached
the report.
"""

import asyncio
import importlib.util
import json
import logging
import sys
import types
from pathlib import Path


def _ensure_import_stub(name, **attrs):
    try:
        __import__(name)
        return
    except ImportError:
        module = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        sys.modules[name] = module


def _load_evaluator():
    """Load the evaluator even when pandas, LightRAG, or dotenv is absent."""
    _ensure_import_stub("pandas")
    _ensure_import_stub("lightrag")
    _ensure_import_stub("lightrag.llm")
    _ensure_import_stub(
        "lightrag.llm.openai",
        openai_complete_if_cache=lambda *args, **kwargs: None,
    )
    _ensure_import_stub("dotenv", load_dotenv=lambda *args, **kwargs: False)

    module_path = (
        Path(__file__).resolve().parents[1] / "reproduce" / "llm_answer_evaluator.py"
    )
    spec = importlib.util.spec_from_file_location(
        "llm_answer_evaluator_multi_file_under_test", module_path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EVAL = _load_evaluator()


def _evaluator():
    evaluator = EVAL.LLMAnswerEvaluator.__new__(EVAL.LLMAnswerEvaluator)
    evaluator.logger = logging.getLogger("llm_evaluator_multi_file")
    evaluator.evaluation_results = []
    evaluator.existing_evaluations = {}
    evaluator.config = types.SimpleNamespace(output_dir=".")
    calls = []

    async def evaluate_single_answer(**kwargs):
        calls.append(kwargs)
        return {
            "success": True,
            "accuracy": 1,
            "question": kwargs["question"],
            "expected_answer": kwargs["expected_answer"],
            "generated_answer": kwargs["generated_answer"],
            "doc_id": kwargs["doc_id"],
        }

    evaluator.evaluate_single_answer = evaluate_single_answer
    evaluator.save_evaluation_results = lambda: None
    evaluator.generate_evaluation_report = lambda total_time: None
    return evaluator, calls


def _write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _scored(evaluator):
    return [
        (
            row["question"],
            row["method"],
            row["generated_answer"],
            row["source_file"],
        )
        for row in evaluator.evaluation_results
    ]


def test_same_type_files_keep_unique_questions_and_latest_duplicate(tmp_path):
    first_rag = tmp_path / "run-a.json"
    second_rag = tmp_path / "run-b.json"
    first_vlm = tmp_path / "vlm-a.json"
    second_vlm = tmp_path / "vlm-b.json"
    _write_json(
        first_rag,
        [
            {
                "doc_id": "housing-manual.pdf",
                "question": "What is the bearing clearance?",
                "expected_answer": "0.05 mm",
                "hybrid_result": {"success": True, "result": "0.05 mm"},
            },
            {
                "doc_id": "housing-manual.pdf",
                "question": "What torque is specified?",
                "expected_answer": "40 Nm",
                "hybrid_result": {"success": True, "result": "40 Nm"},
            },
        ],
    )
    _write_json(
        second_rag,
        [
            {
                "doc_id": "housing-manual.pdf",
                "question": "What torque is specified?",
                "expected_answer": "40 Nm",
                "hybrid_result": {"success": True, "result": "41 Nm"},
                "naive_result": {"success": True, "result": "40 newton metres"},
            }
        ],
    )
    _write_json(
        first_vlm,
        [
            {
                "doc_id": "seal.pdf",
                "question": "Which seal kit?",
                "expected_answer": "green",
                "vlm_result": {"success": True, "result": "green", "model": "vlm-a"},
            }
        ],
    )
    _write_json(
        second_vlm,
        [
            {
                "doc_id": "seal.pdf",
                "question": "Which gasket?",
                "expected_answer": "fiber",
                "vlm_result": {"success": True, "result": "fiber", "model": "vlm-b"},
            }
        ],
    )

    evaluator, calls = _evaluator()
    asyncio.run(
        evaluator.evaluate_multiple_results(
            [str(first_rag), str(second_rag), str(first_vlm), str(second_vlm)],
            evaluation_type="accuracy_only",
        )
    )

    assert _scored(evaluator) == [
        (
            "What is the bearing clearance?",
            "hybrid",
            "0.05 mm",
            str(first_rag),
        ),
        (
            "What torque is specified?",
            "hybrid",
            "41 Nm",
            str(second_rag),
        ),
        (
            "What torque is specified?",
            "naive",
            "40 newton metres",
            str(second_rag),
        ),
        (
            "Which seal kit?",
            "vlm",
            "green",
            str(first_vlm),
        ),
        (
            "Which gasket?",
            "vlm",
            "fiber",
            str(second_vlm),
        ),
    ]
    assert [call["generated_answer"] for call in calls] == [
        "0.05 mm",
        "41 Nm",
        "40 newton metres",
        "green",
        "fiber",
    ]
    assert evaluator.evaluation_results[3]["model"] == "vlm-a"
    assert evaluator.evaluation_results[4]["model"] == "vlm-b"


def test_failed_later_row_does_not_drop_the_earlier_answer(tmp_path):
    first_rag = tmp_path / "run-a.json"
    second_rag = tmp_path / "run-b.json"
    _write_json(
        first_rag,
        [
            {
                "doc_id": "housing-manual.pdf",
                "question": "What torque is specified?",
                "expected_answer": "40 Nm",
                "hybrid_result": {"success": True, "result": "40 Nm"},
            }
        ],
    )
    _write_json(
        second_rag,
        [
            {
                "doc_id": "housing-manual.pdf",
                "question": "What torque is specified?",
                "expected_answer": "40 Nm",
                "hybrid_result": {"success": True, "result": "do not use"},
                "mix_result": {"success": False, "error": "mix down"},
            }
        ],
    )

    evaluator, _calls = _evaluator()
    asyncio.run(
        evaluator.evaluate_multiple_results([str(first_rag), str(second_rag)])
    )

    assert _scored(evaluator) == [
        (
            "What torque is specified?",
            "hybrid",
            "40 Nm",
            str(first_rag),
        )
    ]


def test_evaluation_cap_includes_the_first_file_of_a_type(tmp_path):
    first_rag = tmp_path / "run-a.json"
    second_rag = tmp_path / "run-b.json"
    _write_json(
        first_rag,
        [
            {
                "doc_id": "housing-manual.pdf",
                "question": "What is the bearing clearance?",
                "expected_answer": "0.05 mm",
                "hybrid_result": {"success": True, "result": "0.05 mm"},
            }
        ],
    )
    _write_json(
        second_rag,
        [
            {
                "doc_id": "seal.pdf",
                "question": "Which seal kit?",
                "expected_answer": "green",
                "hybrid_result": {"success": True, "result": "green"},
            }
        ],
    )

    evaluator, calls = _evaluator()
    asyncio.run(
        evaluator.evaluate_multiple_results(
            [str(first_rag), str(second_rag)],
            max_evaluations=1,
        )
    )

    assert [call["question"] for call in calls] == ["What is the bearing clearance?"]
    assert _scored(evaluator) == [
        (
            "What is the bearing clearance?",
            "hybrid",
            "0.05 mm",
            str(first_rag),
        )
    ]
