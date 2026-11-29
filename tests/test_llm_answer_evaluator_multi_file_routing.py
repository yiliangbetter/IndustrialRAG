"""Checkpoint test for LLMAnswerEvaluator.evaluate_multiple_results.

The standard-path flush is covered separately. This file locks the copy of
that flush inside the multi-file loop: ten merged VLM and RAG rows are
written before the eleventh row is scored, and each row keeps its own
results-file path.
"""

import asyncio
import importlib.util
import json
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
        raise AssertionError("evaluate_multiple_results must not call the LLM")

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
            "llm_answer_evaluator_multi_file_under_test", path
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        _restore_import_stubs(saved)


EVAL = _load_evaluator()


class _Config:
    def __init__(self, output_dir):
        self.output_dir = str(output_dir)
        self.api_key = "test-key"
        self.base_url = "http://127.0.0.1:9"
        self.evaluation_type = "comprehensive"
        self.max_evaluations = None
        self.request_timeout = 15
        self.max_retries = 3


def test_multi_file_loop_saves_ten_merged_rows_before_the_eleventh(tmp_path):
    vlm_rows = [
        {
            "doc_id": "seal-manual.pdf",
            "question": f"Checkpoint {index:02d}",
            "expected_answer": "kept",
            "vlm_result": {"success": True, "result": "kept", "model": "gpt-4o"},
        }
        for index in range(1, 7)
    ]
    rag_rows = [
        {
            "doc_id": "housing-manual.pdf",
            "question": f"Checkpoint {index:02d}",
            "expected_answer": "kept",
            "hybrid_result": {"success": True, "result": "kept"},
        }
        for index in range(7, 12)
    ]
    vlm_path = tmp_path / "checkpoint_vlm.json"
    rag_path = tmp_path / "checkpoint_rag.json"
    vlm_path.write_text(json.dumps(vlm_rows), encoding="utf-8")
    rag_path.write_text(json.dumps(rag_rows), encoding="utf-8")
    output_dir = tmp_path / "out"
    evaluator = EVAL.LLMAnswerEvaluator(_Config(output_dir))
    calls = []

    async def fake_evaluate_single_answer(
        question,
        expected_answer,
        generated_answer,
        evidence_pages="",
        evidence_sources="",
        doc_id="",
        evaluation_type="comprehensive",
    ):
        calls.append(question)
        return {
            "doc_id": doc_id,
            "question": question,
            "expected_answer": expected_answer,
            "generated_answer": generated_answer,
            "accuracy": 1,
            "success": True,
            "error": None,
        }

    snapshots = []
    original_save = evaluator.save_evaluation_results

    def save_and_record():
        snapshots.append(tuple(calls))
        original_save()

    evaluator.evaluate_single_answer = fake_evaluate_single_answer
    evaluator.generate_evaluation_report = lambda total_time: None
    evaluator.save_evaluation_results = save_and_record

    asyncio.run(
        evaluator.evaluate_multiple_results(
            [str(vlm_path), str(rag_path)],
            evaluation_type="comprehensive",
        )
    )

    first_ten = tuple(f"Checkpoint {index:02d}" for index in range(1, 11))
    assert snapshots[0] == first_ten
    assert "Checkpoint 11" not in snapshots[0]
    assert snapshots[-1] == first_ten + ("Checkpoint 11",)
    assert len(snapshots) == 2

    saved = json.loads(
        (output_dir / "llm_evaluation_results.json").read_text(encoding="utf-8")
    )
    assert [row["question"] for row in saved] == [
        f"Checkpoint {index:02d}" for index in range(1, 12)
    ]
    assert [row["method"] for row in saved] == ["vlm"] * 6 + ["hybrid"] * 5
    assert [row["source_file"] for row in saved] == [str(vlm_path)] * 6 + [
        str(rag_path)
    ] * 5
    assert saved[0]["model"] == "gpt-4o"
    assert "model" not in saved[6]
    assert {row["doc_id"] for row in saved[:6]} == {"seal-manual.pdf"}
    assert {row["doc_id"] for row in saved[6:]} == {"housing-manual.pdf"}
