"""Channel selection for stored RAG and VLM evaluations.

QA-file discovery, single-answer scoring, resume identity, error-summary
text, report labels, and JSON repair are already covered. These tests lock
which retrieval channels are sent to the scorer, when a batch is flushed,
and how the summary file truncates stored answers.
"""

import asyncio
import importlib.util
import json
import logging
import sys
import types
from pathlib import Path


def _load_evaluator_module():
    """Load the evaluator without pulling LightRAG, pandas, or dotenv."""
    stubs = {
        "pandas": types.ModuleType("pandas"),
        "lightrag": types.ModuleType("lightrag"),
        "lightrag.llm": types.ModuleType("lightrag.llm"),
        "lightrag.llm.openai": types.ModuleType("lightrag.llm.openai"),
        "dotenv": types.ModuleType("dotenv"),
    }
    stubs["lightrag.llm.openai"].openai_complete_if_cache = None
    stubs["dotenv"].load_dotenv = lambda *args, **kwargs: False

    present = set(sys.modules)
    for name, module in stubs.items():
        sys.modules.setdefault(name, module)

    module_path = (
        Path(__file__).resolve().parents[1] / "reproduce" / "llm_answer_evaluator.py"
    )
    path_before = list(sys.path)
    spec = importlib.util.spec_from_file_location(
        "llm_answer_evaluator_result_channels_1129", module_path
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = path_before
        for name in list(sys.modules):
            if name in present:
                continue
            if (
                name == "pandas"
                or name == "dotenv"
                or name.startswith(("lightrag", "dotenv."))
            ):
                sys.modules.pop(name, None)
    return module


EVAL = _load_evaluator_module()


def _bind_evaluator(output_dir):
    evaluator = EVAL.LLMAnswerEvaluator.__new__(EVAL.LLMAnswerEvaluator)
    evaluator.logger = logging.getLogger("llm_evaluator_result_channels")
    evaluator.evaluation_results = []
    evaluator.existing_evaluations = {}
    evaluator.config = types.SimpleNamespace(output_dir=str(output_dir))
    calls = []
    saves = []
    reports = []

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

    def save_evaluation_results():
        saves.append(
            [
                (
                    row["doc_id"],
                    row["question"],
                    row.get("method", ""),
                    row.get("source_file"),
                )
                for row in evaluator.evaluation_results
            ]
        )

    def generate_evaluation_report(total_time):
        reports.append(total_time)

    evaluator.evaluate_single_answer = evaluate_single_answer
    evaluator.save_evaluation_results = save_evaluation_results
    evaluator.generate_evaluation_report = generate_evaluation_report
    return evaluator, calls, saves, reports


def _write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_multiple_results_scores_clean_channels_and_skips_failed_rows(tmp_path):
    vlm_path = tmp_path / "vlm.json"
    rag_path = tmp_path / "rag.json"
    _write_json(
        vlm_path,
        [
            {
                "doc_id": "housing-manual.pdf",
                "question": "What is the bearing clearance?",
                "expected_answer": 0.05,
                "evidence_pages": "4",
                "evidence_sources": "table 2",
                "vlm_result": {
                    "success": True,
                    "result": "0.05 mm",
                    "model": "vlm-housing",
                },
            },
            {
                "doc_id": "housing-manual.pdf",
                "question": "Which gasket?",
                "expected_answer": "fiber",
                "vlm_result": {
                    "success": False,
                    "result": "do not score",
                    "error": "timeout",
                },
            },
            {
                "doc_id": "seal.pdf",
                "question": "Which seal kit?",
                "expected_answer": "green",
                "vlm_result": {
                    "success": True,
                    "result": "green",
                    "model": "vlm-housing",
                },
            },
        ],
    )
    _write_json(
        rag_path,
        [
            {
                "doc_id": "housing-manual.pdf",
                "question": "What torque is specified?",
                "expected_answer": "40 Nm",
                "hybrid_result": {"success": True, "result": "40 Nm"},
                "naive_result": {"success": True, "result": "40 newton metres"},
            },
            {
                "doc_id": "housing-manual.pdf",
                "question": "Which gasket?",
                "expected_answer": "fiber",
                "hybrid_result": {"success": True, "result": "keep me"},
                "mix_result": {"success": False, "error": "mix down"},
            },
            {
                "doc_id": "housing-manual.pdf",
                "question": "What is the bearing clearance?",
                "expected_answer": "0.05 mm",
                "hybrid_result": {"success": True, "result": "stale hybrid"},
                "mix_result": {"success": True, "result": "0.05 mm"},
            },
        ],
    )

    evaluator, calls, saves, reports = _bind_evaluator(tmp_path)
    finished_vlm = {
        "success": True,
        "accuracy": 1,
        "doc_id": "seal.pdf",
        "question": "Which seal kit?",
        "method": "vlm",
        "model": "old-model",
        "source_file": "previous-vlm.json",
    }
    finished_hybrid = {
        "success": True,
        "accuracy": 0,
        "doc_id": "housing-manual.pdf",
        "question": "What is the bearing clearance?",
        "method": "hybrid",
        "source_file": "previous-rag.json",
    }
    kept = {
        "success": True,
        "accuracy": 1,
        "doc_id": "pump.pdf",
        "question": "What is the flow rate?",
        "method": "mix",
        "source_file": "kept.json",
    }
    evaluator.existing_evaluations[("seal.pdf", "Which seal kit?", "vlm")] = (
        finished_vlm
    )
    evaluator.existing_evaluations[
        ("housing-manual.pdf", "What is the bearing clearance?", "hybrid")
    ] = finished_hybrid
    evaluator.evaluation_results = [finished_hybrid, kept, finished_vlm]

    asyncio.run(
        evaluator.evaluate_multiple_results(
            [str(vlm_path), str(rag_path)],
            evaluation_type="accuracy_only",
        )
    )

    assert calls == [
        {
            "question": "What is the bearing clearance?",
            "expected_answer": "0.05",
            "generated_answer": "0.05 mm",
            "evidence_pages": "4",
            "evidence_sources": "table 2",
            "doc_id": "housing-manual.pdf",
            "evaluation_type": "accuracy_only",
        },
        {
            "question": "What torque is specified?",
            "expected_answer": "40 Nm",
            "generated_answer": "40 Nm",
            "evidence_pages": "",
            "evidence_sources": "",
            "doc_id": "housing-manual.pdf",
            "evaluation_type": "accuracy_only",
        },
        {
            "question": "What torque is specified?",
            "expected_answer": "40 Nm",
            "generated_answer": "40 newton metres",
            "evidence_pages": "",
            "evidence_sources": "",
            "doc_id": "housing-manual.pdf",
            "evaluation_type": "accuracy_only",
        },
        {
            "question": "What is the bearing clearance?",
            "expected_answer": "0.05 mm",
            "generated_answer": "0.05 mm",
            "evidence_pages": "",
            "evidence_sources": "",
            "doc_id": "housing-manual.pdf",
            "evaluation_type": "accuracy_only",
        },
    ]
    assert [row["question"] for row in evaluator.evaluation_results] == [
        "What is the flow rate?",
        "What is the bearing clearance?",
        "Which seal kit?",
        "What torque is specified?",
        "What torque is specified?",
        "What is the bearing clearance?",
        "What is the bearing clearance?",
    ]
    assert [row["method"] for row in evaluator.evaluation_results] == [
        "mix",
        "vlm",
        "vlm",
        "hybrid",
        "naive",
        "hybrid",
        "mix",
    ]
    scored_vlm = evaluator.evaluation_results[1]
    assert scored_vlm["model"] == "vlm-housing"
    assert scored_vlm["source_file"] == str(vlm_path)
    assert scored_vlm["accuracy"] == 1
    assert finished_vlm["source_file"] == str(vlm_path)
    assert finished_vlm["model"] == "old-model"
    assert finished_vlm["accuracy"] == 1
    torque_hybrid, torque_naive = evaluator.evaluation_results[3:5]
    assert torque_hybrid["source_file"] == str(rag_path)
    assert torque_naive["source_file"] == str(rag_path)
    assert torque_naive["generated_answer"] == "40 newton metres"
    assert finished_hybrid["source_file"] == str(rag_path)
    assert finished_hybrid["accuracy"] == 0
    assert evaluator.evaluation_results[6]["method"] == "mix"
    assert evaluator.evaluation_results[6]["generated_answer"] == "0.05 mm"
    assert evaluator.evaluation_results[6]["source_file"] == str(rag_path)
    assert kept["source_file"] == "kept.json"
    assert evaluator.evaluation_results.count(finished_vlm) == 1
    assert evaluator.evaluation_results.count(finished_hybrid) == 1
    assert (
        "housing-manual.pdf",
        "What torque is specified?",
        "naive",
    ) in evaluator.existing_evaluations
    assert saves == [
        [
            ("pump.pdf", "What is the flow rate?", "mix", "kept.json"),
            (
                "housing-manual.pdf",
                "What is the bearing clearance?",
                "vlm",
                str(vlm_path),
            ),
            ("seal.pdf", "Which seal kit?", "vlm", str(vlm_path)),
            (
                "housing-manual.pdf",
                "What torque is specified?",
                "hybrid",
                str(rag_path),
            ),
            (
                "housing-manual.pdf",
                "What torque is specified?",
                "naive",
                str(rag_path),
            ),
            (
                "housing-manual.pdf",
                "What is the bearing clearance?",
                "hybrid",
                str(rag_path),
            ),
            (
                "housing-manual.pdf",
                "What is the bearing clearance?",
                "mix",
                str(rag_path),
            ),
        ]
    ]
    assert len(reports) == 1
    assert reports[0] >= 0


def test_multiple_results_cap_counts_raw_rows_for_each_file_type(tmp_path):
    vlm_path = tmp_path / "vlm.json"
    rag_path = tmp_path / "rag.json"
    _write_json(
        vlm_path,
        [
            {
                "doc_id": "seal.pdf",
                "question": "Which gasket?",
                "expected_answer": "fiber",
                "vlm_result": {"success": False, "result": "do not score"},
            },
            {
                "doc_id": "seal.pdf",
                "question": "Which seal kit?",
                "expected_answer": "green",
                "vlm_result": {"success": True, "result": "green", "model": "vlm"},
            },
        ],
    )
    _write_json(
        rag_path,
        [
            {
                "doc_id": "housing-manual.pdf",
                "question": "What torque is specified?",
                "expected_answer": "40 Nm",
                "hybrid_result": {"success": True, "result": "40 Nm"},
            },
            {
                "doc_id": "housing-manual.pdf",
                "question": "Which gasket?",
                "expected_answer": "fiber",
                "hybrid_result": {"success": True, "result": "fiber"},
            },
        ],
    )

    evaluator, calls, saves, reports = _bind_evaluator(tmp_path)
    asyncio.run(
        evaluator.evaluate_multiple_results(
            [str(vlm_path), str(rag_path)],
            evaluation_type="comprehensive",
            max_evaluations=1,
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
    assert evaluator.evaluation_results[0]["method"] == "hybrid"
    assert evaluator.evaluation_results[0]["source_file"] == str(rag_path)
    assert len(saves) == 1
    assert len(reports) == 1


def test_rag_file_routes_on_the_first_row_after_the_cap(tmp_path):
    vlm_first = tmp_path / "vlm-first.json"
    rag_first = tmp_path / "rag-first.json"
    empty = tmp_path / "empty.json"
    vlm_row = {
        "doc_id": "seal.pdf",
        "question": "Which seal kit?",
        "vlm_result": {"success": True, "result": "green"},
    }
    rag_row = {
        "doc_id": "housing-manual.pdf",
        "question": "What torque is specified?",
        "hybrid_result": {"success": True, "result": "40 Nm"},
    }
    _write_json(vlm_first, [vlm_row, rag_row])
    _write_json(rag_first, [rag_row, vlm_row])
    _write_json(empty, [])

    evaluator, calls, saves, reports = _bind_evaluator(tmp_path)
    seen = []

    async def evaluate_vlm_results(rows, evaluation_type):
        seen.append(("vlm", rows, evaluation_type))

    async def evaluate_standard_rag_results(rows, evaluation_type):
        seen.append(("rag", rows, evaluation_type))

    evaluator.evaluate_vlm_results = evaluate_vlm_results
    evaluator.evaluate_standard_rag_results = evaluate_standard_rag_results

    asyncio.run(
        evaluator.evaluate_rag_results(
            str(vlm_first),
            evaluation_type="accuracy_only",
            max_evaluations=1,
        )
    )
    asyncio.run(
        evaluator.evaluate_rag_results(
            str(rag_first),
            evaluation_type="comprehensive",
        )
    )
    asyncio.run(evaluator.evaluate_rag_results(str(empty)))

    assert seen == [
        ("vlm", [vlm_row], "accuracy_only"),
        ("rag", [rag_row, vlm_row], "comprehensive"),
        ("rag", [], "comprehensive"),
    ]
    assert calls == []
    assert saves == []
    assert reports == []


def test_standard_rag_flushes_ten_rows_before_the_eleventh(tmp_path):
    rows = [
        {
            "doc_id": "housing-manual.pdf",
            "question": f"bearing-{index:02d}",
            "expected_answer": "0.05 mm",
            "evidence_pages": "12",
            "evidence_sources": "figure",
            "hybrid_result": {"success": True, "result": "0.05 mm"},
        }
        for index in range(1, 12)
    ]

    evaluator, calls, saves, reports = _bind_evaluator(tmp_path)
    asyncio.run(
        evaluator.evaluate_standard_rag_results(rows, evaluation_type="accuracy_only")
    )

    assert [call["question"] for call in calls] == [
        f"bearing-{index:02d}" for index in range(1, 12)
    ]
    assert {call["expected_answer"] for call in calls} == {"0.05 mm"}
    assert {call["evidence_pages"] for call in calls} == {"12"}
    assert {call["evidence_sources"] for call in calls} == {"figure"}
    assert {call["evaluation_type"] for call in calls} == {"accuracy_only"}
    assert [row.get("source_file") for row in evaluator.evaluation_results] == [
        None
    ] * 11
    assert {row["method"] for row in evaluator.evaluation_results} == {"hybrid"}
    flushed = [f"bearing-{index:02d}" for index in range(1, 11)]
    assert [item[1] for item in saves[0]] == flushed
    assert [item[1] for item in saves[1]] == flushed + ["bearing-11"]
    assert len(saves) == 2
    assert len(reports) == 1


def test_vlm_batch_defaults_a_missing_model_and_keeps_finished_source(tmp_path):
    evaluator, calls, saves, reports = _bind_evaluator(tmp_path)
    finished = {
        "success": True,
        "accuracy": 0,
        "doc_id": "housing-manual.pdf",
        "question": "What torque is specified?",
        "method": "vlm",
        "model": "old-model",
        "source_file": "previous.json",
    }
    evaluator.existing_evaluations[
        ("housing-manual.pdf", "What torque is specified?", "vlm")
    ] = finished
    evaluator.evaluation_results = [finished]

    asyncio.run(
        evaluator.evaluate_vlm_results(
            [
                {
                    "doc_id": "seal.pdf",
                    "question": "Which seal kit?",
                    "expected_answer": "green",
                    "vlm_result": {"success": True, "result": "green"},
                },
                {
                    "doc_id": "seal.pdf",
                    "question": "Which gasket?",
                    "expected_answer": "fiber",
                    "vlm_result": {"success": False, "result": "do not score"},
                },
                {
                    "doc_id": "housing-manual.pdf",
                    "question": "What torque is specified?",
                    "expected_answer": "40 Nm",
                    "vlm_result": {
                        "success": True,
                        "result": "40 Nm",
                        "model": "vlm-housing",
                    },
                },
            ],
            evaluation_type="comprehensive",
        )
    )

    assert calls == [
        {
            "question": "Which seal kit?",
            "expected_answer": "green",
            "generated_answer": "green",
            "evidence_pages": "",
            "evidence_sources": "",
            "doc_id": "seal.pdf",
            "evaluation_type": "comprehensive",
        }
    ]
    assert evaluator.evaluation_results == [
        {
            "success": True,
            "accuracy": 1,
            "question": "Which seal kit?",
            "expected_answer": "green",
            "generated_answer": "green",
            "doc_id": "seal.pdf",
            "method": "vlm",
            "model": "unknown",
        },
        finished,
    ]
    assert finished["source_file"] == "previous.json"
    assert finished["accuracy"] == 0
    assert finished["model"] == "old-model"
    assert len(saves) == 1
    assert len(reports) == 1


def test_saved_summary_truncates_on_the_character_boundary(tmp_path):
    captured = {}

    class _Frame:
        def __init__(self, rows):
            captured["rows"] = rows

        def to_csv(self, path, index=False, encoding="utf-8"):
            captured["csv"] = {
                "path": path,
                "index": index,
                "encoding": encoding,
            }
            Path(path).write_text("summary", encoding=encoding)

    EVAL.pd.DataFrame = _Frame
    evaluator, _calls, _saves, _reports = _bind_evaluator(tmp_path)
    del evaluator.save_evaluation_results

    exact_question = "Q" * 100
    long_question = ("扭" * 50) + "R" * 51
    exact_expected = "E" * 100
    long_expected = "F" * 101
    exact_generated = "G" * 200
    long_generated = "H" * 201
    evaluator.evaluation_results = [
        {
            "doc_id": "housing-manual.pdf",
            "method": "hybrid",
            "source_file": "rag.json",
            "question": exact_question,
            "expected_answer": exact_expected,
            "generated_answer": exact_generated,
            "accuracy": 0,
            "overall_score": 0.0,
            "success": True,
            "error": "",
        },
        {
            "doc_id": "seal.pdf",
            "question": long_question,
            "expected_answer": long_expected,
            "generated_answer": long_generated,
            "accuracy": 1,
            "success": True,
        },
    ]
    results_file = tmp_path / "llm_evaluation_results.json"
    summary_file = tmp_path / "llm_evaluation_summary.csv"
    results_file.write_text("stale", encoding="utf-8")
    summary_file.write_text("stale", encoding="utf-8")

    evaluator.save_evaluation_results()

    stored = json.loads(results_file.read_text(encoding="utf-8"))
    assert stored == evaluator.evaluation_results
    assert "扭" in results_file.read_text(encoding="utf-8")
    assert "\\u" not in results_file.read_text(encoding="utf-8")
    assert not (tmp_path / "llm_evaluation_results.json.tmp").exists()
    assert not (tmp_path / "llm_evaluation_summary.csv.tmp").exists()
    assert summary_file.read_text(encoding="utf-8") == "summary"
    assert captured["csv"] == {
        "path": str(summary_file) + ".tmp",
        "index": False,
        "encoding": "utf-8",
    }
    exact, longer = captured["rows"]
    assert exact["question"] == exact_question
    assert exact["expected_answer"] == exact_expected
    assert exact["generated_answer"] == exact_generated
    assert exact["accuracy"] == 0
    assert exact["overall_score"] == 0.0
    assert exact["method"] == "hybrid"
    assert exact["error"] == ""
    assert longer["question"] == ("扭" * 50) + ("R" * 50) + "..."
    assert longer["expected_answer"] == ("F" * 100) + "..."
    assert longer["generated_answer"] == ("H" * 200) + "..."
    assert longer["method"] == ""
    assert longer["source_file"] == ""
    assert longer["error"] == ""
    assert longer["relevance"] is None
    assert longer["accuracy"] == 1


def test_main_routes_one_file_many_files_and_the_qa_directory(
    tmp_path, monkeypatch, capsys
):
    rag_file = tmp_path / "rag.json"
    vlm_file = tmp_path / "vlm.json"
    rag_file.write_text("[]", encoding="utf-8")
    vlm_file.write_text("[]", encoding="utf-8")
    created = []
    calls = []

    class _Evaluator:
        def __init__(self, config):
            created.append(config)

        async def evaluate_multiple_results(
            self, files, evaluation_type, max_evaluations
        ):
            calls.append(("multiple", list(files), evaluation_type, max_evaluations))

        async def evaluate_rag_results(self, file, evaluation_type, max_evaluations):
            calls.append(("single", file, evaluation_type, max_evaluations))

        async def evaluate_qa_directory(
            self, qa_data_dir, evaluation_type, max_evaluations
        ):
            calls.append(("qa", qa_data_dir, evaluation_type, max_evaluations))

    monkeypatch.setattr(EVAL, "LLMAnswerEvaluator", _Evaluator)
    monkeypatch.delenv("LLM_BINDING_API_KEY", raising=False)

    monkeypatch.setattr(sys, "argv", ["llm_answer_evaluator.py"])
    EVAL.main()
    assert "Error: an OpenAI API key is required" in capsys.readouterr().out
    assert created == []
    assert calls == []

    missing = tmp_path / "missing.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "llm_answer_evaluator.py",
            "--api-key",
            "sk-test",
            "--rag-results-file",
            str(missing),
        ],
    )
    EVAL.main()
    assert f"Error: result file does not exist: {missing}" in capsys.readouterr().out
    assert created == []

    output_dir = tmp_path / "out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "llm_answer_evaluator.py",
            "--api-key",
            "sk-test",
            "--rag-results-files",
            str(rag_file),
            str(vlm_file),
            "--output-dir",
            str(output_dir),
            "--evaluation-type",
            "accuracy_only",
            "--max-evaluations",
            "2",
        ],
    )
    EVAL.main()
    capsys.readouterr()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "llm_answer_evaluator.py",
            "--api-key",
            "sk-test",
            "--rag-results-file",
            str(rag_file),
            "--output-dir",
            str(output_dir),
        ],
    )
    EVAL.main()
    capsys.readouterr()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "llm_answer_evaluator.py",
            "--api-key",
            "sk-test",
            "--output-dir",
            str(output_dir),
        ],
    )
    EVAL.main()

    assert calls == [
        (
            "multiple",
            [str(rag_file), str(vlm_file)],
            "accuracy_only",
            2,
        ),
        ("single", str(rag_file), "comprehensive", None),
        (
            "qa",
            str((Path(EVAL.__file__).resolve().parent / "data").resolve()),
            "comprehensive",
            None,
        ),
    ]
    multi_config, single_config, qa_config = created
    assert multi_config.rag_results_file is None
    assert multi_config.rag_results_files == [str(rag_file), str(vlm_file)]
    assert multi_config.request_timeout == 15
    assert multi_config.max_retries == 3
    assert multi_config.max_evaluations == 2
    assert multi_config.output_dir == str(output_dir)
    assert single_config.rag_results_file == str(rag_file)
    assert single_config.rag_results_files == [str(rag_file)]
    assert single_config.evaluation_type == "comprehensive"
    assert single_config.max_evaluations is None
    assert qa_config.rag_results_files == []
    assert qa_config.rag_results_file is None
    assert qa_config.qa_data_dir == calls[2][1]
