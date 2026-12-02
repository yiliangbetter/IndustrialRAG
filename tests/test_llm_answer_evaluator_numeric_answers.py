"""JSON numbers 0 and 40 stay scored as the text "0" and "40".

QA files and RAG result files store specified torque and bearing clearance
as JSON numbers. `0` is falsy, so treating a missing answer like a false
value would drop a specified torque of 0 or a clearance of 0. Both scoring
paths must pass the decimal text through and must still score the row.
"""

import asyncio
import importlib.util
import json
import sys
import types
from pathlib import Path

MODULE_NAME = "llm_answer_evaluator_numeric_answers_1202"
TORQUE = "What torque is specified?"
CLEARANCE = "What is the bearing clearance?"
DOC_ID = "housing-manual.pdf"


def _ensure_stub(name, module, created):
    if name in sys.modules:
        return
    sys.modules[name] = module
    created.append(name)


def _load_evaluator_module():
    existing = sys.modules.get(MODULE_NAME)
    if existing is not None:
        return existing

    created = []
    pandas = types.ModuleType("pandas")
    pandas.DataFrame = lambda rows: rows
    _ensure_stub("pandas", pandas, created)

    dotenv = types.ModuleType("dotenv")
    dotenv.load_dotenv = lambda *args, **kwargs: None
    _ensure_stub("dotenv", dotenv, created)

    lightrag = types.ModuleType("lightrag")
    llm = types.ModuleType("lightrag.llm")
    openai = types.ModuleType("lightrag.llm.openai")

    async def openai_complete_if_cache(*args, **kwargs):
        raise AssertionError("numeric answer test must not call the LLM")

    openai.openai_complete_if_cache = openai_complete_if_cache
    lightrag.llm = llm
    llm.openai = openai
    _ensure_stub("lightrag", lightrag, created)
    _ensure_stub("lightrag.llm", llm, created)
    _ensure_stub("lightrag.llm.openai", openai, created)

    source = (
        Path(__file__).resolve().parent.parent / "reproduce" / "llm_answer_evaluator.py"
    )
    spec = importlib.util.spec_from_file_location(MODULE_NAME, source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[MODULE_NAME] = module
    spec.loader.exec_module(module)

    for name in created:
        sys.modules.pop(name, None)
    return module


def _evaluator(module, output_dir):
    config = types.SimpleNamespace(
        output_dir=str(output_dir),
        api_key="test-key",
        base_url="http://127.0.0.1:9",
        evaluation_type="accuracy_only",
        max_evaluations=None,
        qa_data_dir=None,
        request_timeout=1,
        max_retries=1,
    )
    evaluator = module.LLMAnswerEvaluator(config)
    evaluator.save_evaluation_results = lambda: None
    evaluator.generate_evaluation_report = lambda total_time: None
    return evaluator


def _record_scores(evaluator):
    scored = []

    async def evaluate_single_answer(**kwargs):
        scored.append(
            {
                "question": kwargs["question"],
                "expected_answer": kwargs["expected_answer"],
                "generated_answer": kwargs["generated_answer"],
                "doc_id": kwargs["doc_id"],
                "evaluation_type": kwargs["evaluation_type"],
                "evidence_pages": kwargs["evidence_pages"],
                "evidence_sources": kwargs["evidence_sources"],
            }
        )
        return {
            "doc_id": kwargs["doc_id"],
            "question": kwargs["question"],
            "expected_answer": kwargs["expected_answer"],
            "generated_answer": kwargs["generated_answer"],
            "success": True,
            "accuracy": 0,
        }

    evaluator.evaluate_single_answer = evaluate_single_answer
    return scored


def _qa_file(directory):
    directory.mkdir()
    path = directory / "qa_results_naive_mm.json"
    path.write_text(
        json.dumps(
            [
                {"question": TORQUE, "correct_answer": 0, "answer": 40},
                {"question": CLEARANCE, "correct_answer": 0, "answer": 0},
            ]
        ),
        encoding="utf-8",
    )
    return path


def _rag_rows():
    return [
        {
            "doc_id": DOC_ID,
            "question": TORQUE,
            "expected_answer": 0,
            "evidence_pages": "12",
            "evidence_sources": "table 2",
            "hybrid_result": {"success": True, "result": 40},
            "mix_result": {"success": True, "result": "40 Nm"},
        },
        {
            "doc_id": DOC_ID,
            "question": CLEARANCE,
            "expected_answer": 0,
            "naive_result": {"success": True, "result": 0},
        },
    ]


def _stored_answers(evaluator):
    return [
        (
            row["question"],
            row["method"],
            row["expected_answer"],
            row["generated_answer"],
        )
        for row in evaluator.evaluation_results
    ]


def test_qa_file_scores_numeric_zero_and_integer_torque(tmp_path):
    module = _load_evaluator_module()
    qa_file = _qa_file(tmp_path / "torque-spec")
    evaluator = _evaluator(module, tmp_path / "qa-out")
    scored = _record_scores(evaluator)

    asyncio.run(
        evaluator.evaluate_qa_files(
            [str(qa_file)],
            evaluation_type="accuracy_only",
        )
    )

    assert scored == [
        {
            "question": TORQUE,
            "expected_answer": "0",
            "generated_answer": "40",
            "doc_id": "torque-spec",
            "evaluation_type": "accuracy_only",
            "evidence_pages": "",
            "evidence_sources": "",
        },
        {
            "question": CLEARANCE,
            "expected_answer": "0",
            "generated_answer": "0",
            "doc_id": "torque-spec",
            "evaluation_type": "accuracy_only",
            "evidence_pages": "",
            "evidence_sources": "",
        },
    ]
    assert _stored_answers(evaluator) == [
        (TORQUE, "qa", "0", "40"),
        (CLEARANCE, "qa", "0", "0"),
    ]
    assert [row["source_file"] for row in evaluator.evaluation_results] == [
        str(qa_file),
        str(qa_file),
    ]


def test_standard_rag_results_score_numeric_zero_and_integer_torque(tmp_path):
    module = _load_evaluator_module()
    rag_file = tmp_path / "housing_rag.json"
    rag_file.write_text(json.dumps(_rag_rows()), encoding="utf-8")
    evaluator = _evaluator(module, tmp_path / "rag-out")
    scored = _record_scores(evaluator)

    asyncio.run(
        evaluator.evaluate_rag_results(
            str(rag_file),
            evaluation_type="accuracy_only",
        )
    )

    assert scored == [
        {
            "question": TORQUE,
            "expected_answer": "0",
            "generated_answer": "40",
            "doc_id": DOC_ID,
            "evaluation_type": "accuracy_only",
            "evidence_pages": "12",
            "evidence_sources": "table 2",
        },
        {
            "question": TORQUE,
            "expected_answer": "0",
            "generated_answer": "40 Nm",
            "doc_id": DOC_ID,
            "evaluation_type": "accuracy_only",
            "evidence_pages": "12",
            "evidence_sources": "table 2",
        },
        {
            "question": CLEARANCE,
            "expected_answer": "0",
            "generated_answer": "0",
            "doc_id": DOC_ID,
            "evaluation_type": "accuracy_only",
            "evidence_pages": "",
            "evidence_sources": "",
        },
    ]
    assert _stored_answers(evaluator) == [
        (TORQUE, "hybrid", "0", "40"),
        (TORQUE, "mix", "0", "40 Nm"),
        (CLEARANCE, "naive", "0", "0"),
    ]


def test_multi_file_results_score_numeric_zero_and_integer_torque(tmp_path):
    module = _load_evaluator_module()
    rag_file = tmp_path / "housing_multi.json"
    rag_file.write_text(json.dumps(_rag_rows()), encoding="utf-8")
    evaluator = _evaluator(module, tmp_path / "multi-out")
    scored = _record_scores(evaluator)

    asyncio.run(
        evaluator.evaluate_multiple_results(
            [str(rag_file)],
            evaluation_type="accuracy_only",
        )
    )

    assert scored == [
        {
            "question": TORQUE,
            "expected_answer": "0",
            "generated_answer": "40",
            "doc_id": DOC_ID,
            "evaluation_type": "accuracy_only",
            "evidence_pages": "12",
            "evidence_sources": "table 2",
        },
        {
            "question": TORQUE,
            "expected_answer": "0",
            "generated_answer": "40 Nm",
            "doc_id": DOC_ID,
            "evaluation_type": "accuracy_only",
            "evidence_pages": "12",
            "evidence_sources": "table 2",
        },
        {
            "question": CLEARANCE,
            "expected_answer": "0",
            "generated_answer": "0",
            "doc_id": DOC_ID,
            "evaluation_type": "accuracy_only",
            "evidence_pages": "",
            "evidence_sources": "",
        },
    ]
    assert _stored_answers(evaluator) == [
        (TORQUE, "hybrid", "0", "40"),
        (TORQUE, "mix", "0", "40 Nm"),
        (CLEARANCE, "naive", "0", "0"),
    ]
    assert [row["source_file"] for row in evaluator.evaluation_results] == [
        str(rag_file),
        str(rag_file),
        str(rag_file),
    ]
