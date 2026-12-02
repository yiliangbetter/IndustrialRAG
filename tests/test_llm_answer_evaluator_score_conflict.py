"""Explicit accuracy beats a contradictory keyword. A broken object is still stored."""

import asyncio
import importlib.util
import sys
import types
from pathlib import Path

MODULE_NAME = "llm_answer_evaluator_score_conflict_1202"
FALLBACK_REASONING = "JSON parsing failed, so detailed evaluation data is unavailable."
CLEARANCE = "What is the bearing clearance?"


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
        raise AssertionError("score conflict test must not call the LLM")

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
    return module.LLMAnswerEvaluator(config)


def test_explicit_score_beats_conflicting_keyword(tmp_path):
    evaluator = _evaluator(_load_evaluator_module(), tmp_path / "conflict")

    correct_zero = evaluator.create_fallback_evaluation(
        'The answer is correct. {"accuracy": 0, "relevance": 0.0}'
    )
    wrong_one = evaluator.create_fallback_evaluation(
        'The answer is wrong. {"accuracy": 1}'
    )
    unquoted_zero = evaluator.create_fallback_evaluation("The answer is correct 0")
    rejected = evaluator.create_fallback_evaluation('{"accuracy": 2}')
    bad_relevance = evaluator.create_fallback_evaluation(
        '{"accuracy": 0, "relevance": 1.2.3}'
    )

    assert correct_zero["accuracy"] == 0
    assert correct_zero["relevance"] == 0.0
    assert wrong_one["accuracy"] == 1
    assert wrong_one["relevance"] is None
    assert unquoted_zero["accuracy"] == 0
    assert rejected["accuracy"] == 0
    assert bad_relevance["accuracy"] == 0
    assert bad_relevance["relevance"] is None


def test_unparseable_object_is_stored_as_successful_zero(tmp_path):
    module = _load_evaluator_module()
    evaluator = _evaluator(module, tmp_path / "broken-object")
    calls = []

    async def openai_complete_if_cache(*args, **kwargs):
        calls.append(kwargs)
        return "{broken}"

    module.openai_complete_if_cache = openai_complete_if_cache

    result = asyncio.run(
        evaluator.evaluate_single_answer(
            question=CLEARANCE,
            expected_answer="0.10 mm",
            generated_answer="0.10 mm",
            evidence_pages="12",
            evidence_sources="figure",
            doc_id="housing-manual.pdf",
            evaluation_type="accuracy_only",
        )
    )

    assert calls and calls[0]["model"] == "gpt-4o-mini"
    assert len(calls) == 1
    assert result["success"] is True
    assert result["error"] is None
    assert result["accuracy"] == 0
    assert result["relevance"] is None
    assert result["overall_score"] is None
    assert result["reasoning"] == FALLBACK_REASONING
    assert result["question"] == CLEARANCE
    assert result["expected_answer"] == "0.10 mm"
    assert result["generated_answer"] == "0.10 mm"
    assert result["evidence_pages"] == "12"
    assert result["evidence_sources"] == "figure"
    assert result["doc_id"] == "housing-manual.pdf"
    assert result["evaluation_type"] == "accuracy_only"
