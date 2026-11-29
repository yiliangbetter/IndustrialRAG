"""Routing tests for LLMAnswerEvaluator.evaluate_multiple_results.

A mixed RAG/VLM batch decides which answers are scored, which failed rows
are dropped, and which completed scores are reused. These tests stub the
single-answer call and do not contact an LLM.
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


def _write_results(path, rows):
    path.write_text(json.dumps(rows), encoding="utf-8")
    return str(path)


def _load_saved(output_dir):
    saved = output_dir / "llm_evaluation_results.json"
    return json.loads(saved.read_text(encoding="utf-8"))


def _make_evaluator(output_dir):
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
        calls.append(
            {
                "question": question,
                "expected_answer": expected_answer,
                "generated_answer": generated_answer,
                "evidence_pages": evidence_pages,
                "evidence_sources": evidence_sources,
                "doc_id": doc_id,
                "evaluation_type": evaluation_type,
            }
        )
        return {
            "doc_id": doc_id,
            "question": question,
            "expected_answer": expected_answer,
            "generated_answer": generated_answer,
            "accuracy": 1,
            "success": True,
            "error": None,
        }

    reports = []

    def record_report(total_time):
        reports.append(total_time)

    evaluator.evaluate_single_answer = fake_evaluate_single_answer
    evaluator.generate_evaluation_report = record_report
    return evaluator, calls, reports


def _channel(result, success=True):
    return {"success": success, "result": result}


class TestMultiFileEvaluationRouting:
    def test_failed_mix_skips_row_and_clean_channels_are_scored(self, tmp_path):
        rag_path = _write_results(
            tmp_path / "bearing_channels.json",
            [
                {
                    "doc_id": "housing-manual.pdf",
                    "question": "What is the bearing clearance?",
                    "expected_answer": "0.05 mm",
                    "evidence_pages": "12",
                    "evidence_sources": "housing-manual.pdf#page=12",
                    "hybrid_result": _channel("0.05 mm"),
                    "naive_result": _channel("0.04 mm"),
                },
                {
                    "doc_id": "housing-manual.pdf",
                    "question": "Which gasket material?",
                    "expected_answer": "nitrile",
                    "hybrid_result": _channel("nitrile"),
                    "mix_result": _channel("cork", success=False),
                    "naive_result": _channel("nitrile"),
                },
            ],
        )
        output_dir = tmp_path / "out"
        evaluator, calls, reports = _make_evaluator(output_dir)

        asyncio.run(
            evaluator.evaluate_multiple_results(
                [rag_path],
                evaluation_type="accuracy_only",
            )
        )

        assert [call["question"] for call in calls] == [
            "What is the bearing clearance?",
            "What is the bearing clearance?",
        ]
        assert [call["generated_answer"] for call in calls] == ["0.05 mm", "0.04 mm"]
        assert {call["evaluation_type"] for call in calls} == {"accuracy_only"}
        assert {call["evidence_pages"] for call in calls} == {"12"}
        assert {call["evidence_sources"] for call in calls} == {
            "housing-manual.pdf#page=12"
        }
        assert {call["doc_id"] for call in calls} == {"housing-manual.pdf"}

        saved = _load_saved(output_dir)
        assert [(row["method"], row["generated_answer"]) for row in saved] == [
            ("hybrid", "0.05 mm"),
            ("naive", "0.04 mm"),
        ]
        assert {row["source_file"] for row in saved} == {rag_path}
        assert all(row["question"] != "Which gasket material?" for row in saved)
        assert reports and reports[0] >= 0

    def test_completed_hybrid_is_reused_and_new_mix_is_scored(self, tmp_path):
        output_dir = tmp_path / "out"
        output_dir.mkdir()
        (output_dir / "llm_evaluation_results.json").write_text(
            json.dumps(
                [
                    {
                        "doc_id": "housing-manual.pdf",
                        "question": "What torque is specified?",
                        "method": "hybrid",
                        "expected_answer": "40 Nm",
                        "generated_answer": "40 Nm",
                        "accuracy": 0,
                        "success": True,
                        "source_file": "results/old_hybrid.json",
                    }
                ]
            ),
            encoding="utf-8",
        )
        rag_path = _write_results(
            tmp_path / "torque_resume.json",
            [
                {
                    "doc_id": "housing-manual.pdf",
                    "question": "What torque is specified?",
                    "expected_answer": "40 Nm",
                    "hybrid_result": _channel("40 newton-meters"),
                    "mix_result": _channel("40 Nm"),
                }
            ],
        )
        evaluator, calls, reports = _make_evaluator(output_dir)

        asyncio.run(
            evaluator.evaluate_multiple_results(
                [rag_path],
                evaluation_type="comprehensive",
            )
        )

        assert calls == [
            {
                "question": "What torque is specified?",
                "expected_answer": "40 Nm",
                "generated_answer": "40 Nm",
                "evidence_pages": "",
                "evidence_sources": "",
                "doc_id": "housing-manual.pdf",
                "evaluation_type": "comprehensive",
            }
        ]
        saved = _load_saved(output_dir)
        by_method = {row["method"]: row for row in saved}
        assert set(by_method) == {"hybrid", "mix"}
        assert by_method["hybrid"]["accuracy"] == 0
        assert by_method["hybrid"]["generated_answer"] == "40 Nm"
        assert by_method["hybrid"]["source_file"] == rag_path
        assert by_method["mix"]["accuracy"] == 1
        assert by_method["mix"]["generated_answer"] == "40 Nm"
        assert by_method["mix"]["source_file"] == rag_path
        assert all(row["generated_answer"] != "40 newton-meters" for row in saved)
        assert reports and reports[0] >= 0

    def test_limit_keeps_one_row_from_each_file_type(self, tmp_path):
        vlm_path = _write_results(
            tmp_path / "seal_vlm.json",
            [
                {
                    "doc_id": "seal-manual.pdf",
                    "question": "Which seal kit?",
                    "expected_answer": "kit-a",
                    "vlm_result": {
                        "success": True,
                        "result": "kit-a",
                        "model": "gpt-4o",
                    },
                },
                {
                    "doc_id": "seal-manual.pdf",
                    "question": "Which spare seal?",
                    "expected_answer": "kit-b",
                    "vlm_result": {
                        "success": True,
                        "result": "kit-b",
                        "model": "gpt-4o",
                    },
                },
            ],
        )
        rag_path = _write_results(
            tmp_path / "torque_rag.json",
            [
                {
                    "doc_id": "torque-spec.pdf",
                    "question": "What torque is specified?",
                    "expected_answer": "40 Nm",
                    "hybrid_result": _channel("40 Nm"),
                },
                {
                    "doc_id": "torque-spec.pdf",
                    "question": "What is the bearing clearance?",
                    "expected_answer": "0.05 mm",
                    "hybrid_result": _channel("0.05 mm"),
                },
            ],
        )
        output_dir = tmp_path / "out"
        evaluator, calls, reports = _make_evaluator(output_dir)

        asyncio.run(
            evaluator.evaluate_multiple_results(
                [vlm_path, rag_path],
                evaluation_type="accuracy_only",
                max_evaluations=1,
            )
        )

        assert [call["question"] for call in calls] == [
            "Which seal kit?",
            "What torque is specified?",
        ]
        assert [call["doc_id"] for call in calls] == [
            "seal-manual.pdf",
            "torque-spec.pdf",
        ]
        saved = _load_saved(output_dir)
        assert [
            (row["method"], row["question"], row["source_file"]) for row in saved
        ] == [
            ("vlm", "Which seal kit?", vlm_path),
            ("hybrid", "What torque is specified?", rag_path),
        ]
        assert saved[0]["model"] == "gpt-4o"
        assert "model" not in saved[1]
        assert reports and reports[0] >= 0

    def test_progress_is_saved_after_every_tenth_result(self, tmp_path):
        rows = [
            {
                "doc_id": "housing-manual.pdf",
                "question": f"Checkpoint {index:02d}",
                "expected_answer": "kept",
                "hybrid_result": _channel("kept"),
            }
            for index in range(1, 12)
        ]
        rag_path = _write_results(tmp_path / "checkpoint.json", rows)
        output_dir = tmp_path / "out"
        evaluator, calls, reports = _make_evaluator(output_dir)
        snapshots = []
        original_save = evaluator.save_evaluation_results

        def save_and_record():
            snapshots.append(tuple(call["question"] for call in calls))
            original_save()

        evaluator.save_evaluation_results = save_and_record

        asyncio.run(
            evaluator.evaluate_multiple_results(
                [rag_path],
                evaluation_type="comprehensive",
            )
        )

        assert snapshots[0] == tuple(
            f"Checkpoint {index:02d}" for index in range(1, 11)
        )
        assert "Checkpoint 11" not in snapshots[0]
        assert snapshots[-1][-1] == "Checkpoint 11"
        saved = _load_saved(output_dir)
        assert [row["question"] for row in saved] == [
            f"Checkpoint {index:02d}" for index in range(1, 12)
        ]
        assert {row["method"] for row in saved} == {"hybrid"}
        assert reports and reports[0] >= 0
