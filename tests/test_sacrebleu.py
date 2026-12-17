"""Real lexical metrics with deterministic CSVs; no model or network required."""

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from statistics import fmean
from unittest.mock import patch

import compare_models
import score_sacrebleu as scorer
import run_benchmark
from src.benchmark_runtime import collect_statistics


class SacreBLEUTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.stdout = redirect_stdout(io.StringIO())
        self.stderr = redirect_stderr(io.StringIO())
        self.stdout.__enter__()
        self.stderr.__enter__()
        self.addCleanup(self.stdout.__exit__, None, None, None)
        self.addCleanup(self.stderr.__exit__, None, None, None)

    def write(self, path, rows):
        rows = [{"classification": "normal", **row} for row in rows]
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def workflow(self, name="workflow", model="A", instruction="Translate", invalid=()):
        folder = self.root / name
        folder.mkdir()
        (folder / "translations").mkdir()
        inputs = [{"id": f"{i:03}", "classification": "normal", "category": "ui" if i < 3 else "support",
                   "source": f"English test {i}", "reference": ref}
                  for i, ref in enumerate(["Labas", "Tai yra ilgas lietuviskas bandymo sakinys.", "Aciu uz jusu pagalba siandien."], 1)]
        self.write(folder / "input.csv", inputs)
        rows = [{**row, "model": model, "prediction": row["reference"] if i == 0 else "Tai buvo kitoks bandymo sakinys.",
                 "finish_reason": "length" if i in invalid else "stop", "elapsed_seconds": "0.5", "error": ""}
                for i, row in enumerate(inputs)]
        self.write(folder / "translations" / "run.csv", rows)
        run = {"run_number": 1, "model": model, "instruction_variant": "custom", "instruction_text": instruction,
               "translation_csv": "translations/run.csv", "test_log": "logs/run.log", "status": "scoring_failed"}
        report = {"model": model, "status": "partial", "runs": [run], "html_enabled": False,
                  "input_file": "input.csv", "input_segments": len(inputs), "input_sha256": scorer.digest(folder / "input.csv"),
                  "comet_model": "metric", "max_tokens": 512, "temperature": 0, "seed": 42}
        (folder / "report.json").write_text(json.dumps(report), encoding="utf-8")
        return folder, report, inputs, rows

    def test_real_scores_are_corpus_aggregates_with_per_id_diagnostics_and_signatures(self):
        folder, report, inputs, _ = self.workflow()
        with patch("score_translations.load_evaluator", side_effect=AssertionError("COMET must not run")):
            self.assertEqual(scorer.score_workflow(report, folder), 0)
        run = report["runs"][0]
        self.assertEqual(run["status"], "scoring_failed")
        rows, summary = scorer.read_output(folder / run["sacrebleu_summary"], folder / run["translation_csv"])
        self.assertEqual([row["id"] for row in rows], ["001", "002", "003"])
        self.assertAlmostEqual(float(rows[0]["bleu_score"]), 100)
        self.assertEqual(float(rows[0]["chrfpp_score"]), 100)
        self.assertNotAlmostEqual(summary["corpus_bleu"], fmean(float(row["bleu_score"]) for row in rows))
        self.assertIn("nw:2", summary["configuration"]["chrfpp_signature"])
        self.assertIn("eff:no", summary["configuration"]["bleu_signature"])
        self.assertIn("eff:yes", summary["configuration"]["sentence_bleu_signature"])
        collect_statistics(run, inputs, folder)
        self.assertEqual(run["statistics"]["corpus_chrfpp"], summary["corpus_chrfpp"])

    def test_excluded_rows_and_all_invalid_inputs_are_not_zero_scored(self):
        folder, report, _, _ = self.workflow(invalid=(1,))
        self.assertEqual(scorer.score_workflow(report, folder), 1)
        run = report["runs"][0]
        self.assertIsNone(run["segments"][1]["chrfpp_score"])
        self.assertIn("unfinished", run["segments"][1]["sacrebleu_error"])
        self.assertEqual(run["statistics"]["sacrebleu_scored_segments"], 2)
        folder, report, _, _ = self.workflow("invalid", invalid=(0, 1, 2))
        self.assertEqual(scorer.score_workflow(report, folder), 1)
        stats = report["runs"][0]["statistics"]
        self.assertIsNone(stats["corpus_bleu"])
        self.assertIsNone(stats["corpus_chrfpp"])

    def test_reuse_force_corrupt_output_and_changed_translations(self):
        folder, report, inputs, rows = self.workflow()
        scorer.score_workflow(report, folder)
        run = report["runs"][0]
        first = folder / run["sacrebleu_csv"]
        scorer.score_workflow(report, folder)
        self.assertTrue(run["sacrebleu_reused"])
        scorer.score_workflow(report, folder, force=True)
        forced = folder / run["sacrebleu_csv"]
        self.assertNotEqual(forced, first)
        forced.write_text("corrupt", encoding="utf-8")
        scorer.score_workflow(report, folder)
        scorer.read_output(folder / run["sacrebleu_summary"], folder / run["translation_csv"])
        rows[1]["prediction"] = rows[1]["reference"]
        self.write(folder / run["translation_csv"], rows)
        with self.assertRaisesRegex(ValueError, "changed"):
            collect_statistics(run, inputs, folder)
        scorer.score_workflow(report, folder)
        self.assertFalse(run["sacrebleu_reused"])
        self.assertTrue(first.exists())

    def test_interruption_retains_first_run_and_recovery_only_scores_missing_run(self):
        folder, report, _, _ = self.workflow()
        report["runs"].append({**report["runs"][0], "run_number": 2})
        original = scorer.score_file
        calls = 0
        def interrupted(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise KeyboardInterrupt
            return original(*args, **kwargs)
        with patch.object(scorer, "score_file", side_effect=interrupted):
            with self.assertRaises(KeyboardInterrupt):
                scorer.score_workflow(report, folder)
        self.assertTrue((folder / report["runs"][0]["sacrebleu_csv"]).exists())
        scorer.score_workflow(report, folder)
        self.assertTrue(report["runs"][0]["sacrebleu_reused"])
        self.assertFalse(report["runs"][1]["sacrebleu_reused"])

    def test_standalone_workflow_rebuilds_reports_without_comet_and_backs_up_json(self):
        folder, report, _, _ = self.workflow()
        original = (folder / "report.json").read_bytes()
        self.assertEqual(scorer.main(["--workflow", str(folder), "--html"]), 0)
        saved = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["status"], "partial")  # COMET is still missing.
        self.assertEqual(next((folder / "logs").glob("report_before_sacrebleu_*.json")).read_bytes(), original)
        self.assertIn("chrF++", (folder / "report.md").read_text(encoding="utf-8"))
        page = (folder / saved["html_export"]["path"]).read_text(encoding="utf-8")
        self.assertIn('aria-label="Shared-ID chrF++"', page)
        self.assertIn("nw:2", page)

    def test_shared_id_corpus_comparisons_work_without_comet_for_models_and_prompts(self):
        first = self.workflow("A", model="A", invalid=(1,))
        second = self.workflow("B", model="B", invalid=(2,))
        for folder, report, _, _ in (first, second):
            scorer.score_workflow(report, folder)
        result = compare_models.build_comparison([(f / "report.json", r) for f, r, _, _ in (first, second)])
        self.assertEqual(result["groups"][0]["common_sacrebleu_ids"], ["001"])
        heatmap = result["heatmap_groups"][0]
        self.assertEqual(heatmap["metrics"]["chrfpp"]["common_ids"], ["001"])
        self.assertTrue(all(value == 100 for value in heatmap["metrics"]["chrfpp"]["values"].values()))
        self.assertTrue(all(value == 0 for value in heatmap["metrics"]["bleu"]["values"].values()))
        self.assertEqual(result["groups"][0]["common_scored_ids"], [])
        for entry in result["entries"]:
            self.assertEqual(entry["statistics"]["common_corpus_chrfpp"], 100)
            self.assertEqual(entry["statistics"]["common_corpus_bleu"], 0)  # Standard fixed-order corpus BLEU on one short string.
            self.assertEqual(entry["statistics"]["chrfpp_rank"], 1)
            self.assertIsNone(entry["statistics"]["quality_rank"])
        self.assertEqual(result["pairs"][0]["lexical_scores"]["corpus_chrfpp"]["delta_a_minus_b"], 0)
        destination = compare_models.write_comparison(result, self.root / "compare")
        page = destination.read_text(encoding="utf-8")
        self.assertNotIn('id="quality-metric"', page)
        for suffix in ("", "-bleu", "-chrfpp"):
            for kind in ("quality", "distribution", "scatter"):
                self.assertIn(f'id="{kind}-chart{suffix}"', page)
        self.assertIn("Shared-ID chrF++", page)
        self.assertIn("chrfpp_score", (destination.parent / "segments.csv").read_text(encoding="utf-8-sig"))
        third = self.workflow("prompt", model="A", instruction="Different prompt")
        scorer.score_workflow(third[1], third[0])
        result = compare_models.build_comparison([(f / "report.json", r) for f, r, _, _ in (first, third)])
        self.assertEqual(len(result["prompt_groups"]), 1)
        self.assertTrue(all(entry["prompt_statistics"]["chrfpp_rank"] is not None for entry in result["entries"]))

    def test_snapshot_and_external_paths_are_rejected(self):
        folder, report, _, _ = self.workflow()
        report["runs"][0]["translation_csv"] = "../outside.csv"
        with self.assertRaisesRegex(ValueError, "outside workflow"):
            scorer.score_workflow(report, folder)
        report["runs"][0]["translation_csv"] = "translations/run.csv"
        (folder / "input.csv").write_text("changed", encoding="utf-8")
        with self.assertRaises(ValueError):
            scorer.score_workflow(report, folder)

    def test_incompatible_signatures_do_not_receive_shared_lexical_rankings(self):
        first = self.workflow("A", model="A")
        second = self.workflow("B", model="B")
        for folder, report, _, _ in (first, second):
            scorer.score_workflow(report, folder)
        result = compare_models.build_comparison([(f / "report.json", r) for f, r, _, _ in (first, second)])
        result["entries"][0]["sacrebleu_configuration"] = {"version": "different"}
        pairs, notices = [], []
        compare_models.compare_lexical(result["groups"][0], result["entries"], pairs, notices,
                                      metric_key="statistics", identity_key="model")
        self.assertEqual(result["groups"][0]["common_sacrebleu_ids"], [])
        self.assertEqual(pairs, [])
        self.assertTrue(notices)
        self.assertTrue(all(entry["statistics"]["chrfpp_rank"] is None for entry in result["entries"]))

    def test_standalone_csv_mode(self):
        folder, _, _, _ = self.workflow()
        output = self.root / "scores"
        self.assertEqual(scorer.main(["--input", str(folder / "translations/run.csv"), "--output-dir", str(output)]), 0)
        self.assertEqual(len(list(output.glob("*.csv"))), 1)
        self.assertEqual(len(list(output.glob("*.summary.json"))), 1)

    def test_benchmark_runs_lexical_stage_after_comet_failure_before_reports(self):
        source = self.root / "input.csv"
        self.write(source, [{"id": "001", "category": "ui", "source": "Hello", "reference": "Tai yra lietuviskas bandymo sakinys."}])
        events = []
        def worker(command, log_path):
            if command[1] == "-c":
                return 0, .01
            events.append("translate")
            path = Path(command[command.index("--output") + 1])
            self.write(path, [{"id": "001", "category": "ui", "source": "Hello", "reference": "Tai yra lietuviskas bandymo sakinys.",
                               "prediction": "Tai yra lietuviskas bandymo sakinys.", "model": "model", "finish_reason": "stop", "error": "", "elapsed_seconds": "1"}])
            return 0, 1
        def comet_failure(report, folder, **kwargs):
            events.append("comet")
            for run in report["runs"]:
                run["status"] = "scoring_failed"
            raise RuntimeError("COMET worker stopped")
        original = scorer.score_workflow
        def lexical(report, folder, **kwargs):
            events.append("sacrebleu")
            self.assertFalse((folder / "report.md").exists())
            return original(report, folder, **kwargs)
        with patch.object(run_benchmark, "run_command", side_effect=worker), patch.object(run_benchmark.workflow_scorer, "score_workflow", side_effect=comet_failure), patch.object(scorer, "score_workflow", side_effect=lexical):
            self.assertEqual(run_benchmark.main(["--input", str(source), "--model", "model", "--instructions", "strict_json", "--output-dir", str(self.root), "--no-html"]), 1)
        self.assertEqual(events, ["translate", "comet", "sacrebleu"])
        folder = next(self.root.glob("tester_*"))
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["runs"][0]["statistics"]["corpus_chrfpp"], 100)
        self.assertIsNone(report["runs"][0]["statistics"]["mean_comet_score"])


if __name__ == "__main__":
    unittest.main()
