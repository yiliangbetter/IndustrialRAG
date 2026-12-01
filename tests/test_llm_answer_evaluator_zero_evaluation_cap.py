"""A zero evaluation cap scores every row. A positive cap keeps the first rows."""

import asyncio
import importlib.util
import json
import sys
import types
from pathlib import Path

MODULE_NAME = "llm_answer_evaluator_zero_cap_1201"
CLEARANCE = "What is the bearing clearance?"
TORQUE = "What torque is specified?"
SEAL = "Which seal kit?"
QUESTIONS = (CLEARANCE, TORQUE, SEAL)
ANSWERS = {
    CLEARANCE: "0.10 mm",
    TORQUE: "40 Nm",
    SEAL: "SK-9",
}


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
        raise AssertionError("evaluation cap test must not call the LLM")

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


def _qa_file(directory):
    directory.mkdir()
    path = directory / "qa_results_naive_mm.json"
    path.write_text(
        json.dumps(
            [
                {
                    "question": question,
                    "correct_answer": ANSWERS[question],
                    "answer": ANSWERS[question],
                }
                for question in QUESTIONS
            ]
        ),
        encoding="utf-8",
    )
    return path


def _rag_file(directory):
    directory.mkdir()
    path = directory / "housing_rag.json"
    rows = []
    for question in QUESTIONS:
        rows.append(
            {
                "doc_id": "housing-manual.pdf",
                "question": question,
                "expected_answer": ANSWERS[question],
                "hybrid_result": {
                    "success": True,
                    "result": ANSWERS[question],
                },
            }
        )
    path.write_text(json.dumps(rows), encoding="utf-8")
    return path


def _record_answers(evaluator):
    scored = []

    async def evaluate_single_answer(**kwargs):
        scored.append(kwargs["question"])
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


def test_zero_cap_scores_every_qa_question(tmp_path):
    module = _load_evaluator_module()
    qa_file = _qa_file(tmp_path / "seal-kit")

    unlimited = _evaluator(module, tmp_path / "qa-zero")
    scored_all = _record_answers(unlimited)
    asyncio.run(unlimited.evaluate_qa_files([str(qa_file)], max_evaluations=0))

    capped = _evaluator(module, tmp_path / "qa-two")
    scored_two = _record_answers(capped)
    asyncio.run(capped.evaluate_qa_files([str(qa_file)], max_evaluations=2))

    assert scored_all == [CLEARANCE, TORQUE, SEAL]
    assert scored_two == [CLEARANCE, TORQUE]


def test_zero_cap_keeps_every_single_file_rag_row(tmp_path):
    module = _load_evaluator_module()
    rag_file = _rag_file(tmp_path / "rag-src")

    async def run(cap, output_name):
        evaluator = _evaluator(module, tmp_path / output_name)
        seen = {}

        async def evaluate_standard_rag_results(rows, evaluation_type):
            seen["questions"] = [row["question"] for row in rows]
            seen["evaluation_type"] = evaluation_type

        async def evaluate_vlm_results(rows, evaluation_type):
            raise AssertionError("housing rows are standard RAG results")

        evaluator.evaluate_standard_rag_results = evaluate_standard_rag_results
        evaluator.evaluate_vlm_results = evaluate_vlm_results
        await evaluator.evaluate_rag_results(
            str(rag_file),
            evaluation_type="accuracy_only",
            max_evaluations=cap,
        )
        return seen

    unlimited = asyncio.run(run(0, "rag-zero"))
    capped = asyncio.run(run(2, "rag-two"))

    assert unlimited == {
        "questions": [CLEARANCE, TORQUE, SEAL],
        "evaluation_type": "accuracy_only",
    }
    assert capped["questions"] == [CLEARANCE, TORQUE]


def test_zero_cap_keeps_every_multi_file_rag_row(tmp_path):
    module = _load_evaluator_module()
    rag_file = _rag_file(tmp_path / "multi-src")

    unlimited = _evaluator(module, tmp_path / "multi-zero")
    scored_all = _record_answers(unlimited)
    asyncio.run(
        unlimited.evaluate_multiple_results(
            [str(rag_file)],
            evaluation_type="accuracy_only",
            max_evaluations=0,
        )
    )

    capped = _evaluator(module, tmp_path / "multi-two")
    scored_two = _record_answers(capped)
    asyncio.run(
        capped.evaluate_multiple_results(
            [str(rag_file)],
            evaluation_type="accuracy_only",
            max_evaluations=2,
        )
    )

    assert scored_all == [CLEARANCE, TORQUE, SEAL]
    assert scored_two == [CLEARANCE, TORQUE]
