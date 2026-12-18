"""Model comparisons must align datasets, preserve missing scores and package offline reports."""

import csv
import hashlib
import io
import json
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path
from contextlib import redirect_stdout
from unittest.mock import patch

import compare_models as comparison


class PromptCatalogParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.active = False
        self.hashes, self.text, self.tags = [], [], []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "div" and attributes.get("id") == "prompt-definitions":
            self.active = True
        if self.active:
            self.tags.append(tag)
            if tag == "details":
                self.hashes.append(attributes["data-prompt-sha256"])

    def handle_endtag(self, tag):
        if self.active and tag == "div":
            self.active = False

    def handle_data(self, data):
        if self.active:
            self.text.append(data)


class CrossComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def workflow(self, name, model, scores=None, *, source="Hello", prompt="Translate", checkpoint="metric", max_tokens=512, created="2026-12-16T12:00:00+00:00"):
        folder = self.root / name
        folder.mkdir()
        (folder / "translations").mkdir()
        (folder / "comet").mkdir()
        inputs = [{"id": f"{index:03}", "category": "ui", "source": f"{source} {index}", "reference": f"Reference {index}"} for index in range(1, 4)]
        def write(path, fields, rows):
            with path.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
        snapshot = folder / "input.csv"
        write(snapshot, list(inputs[0]), inputs)
        translated = [{**row, "model": model, "prediction": f"Prediction {index}", "finish_reason": "stop", "elapsed_seconds": str(index), "error": ""} for index, row in enumerate(inputs, 1)]
        write(folder / "translations/run.csv", list(translated[0]), translated)
        run = {"run_number": 1, "model": model, "status": "completed" if scores else "scoring_failed",
               "instruction_variant": "basic", "instruction_text": prompt,
               "instruction_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
               "translation_csv": "translations/run.csv", "translation_wall_seconds": 6}
        if scores is not None:
            scored = [{**row, "comet_score": score if score is not None else "", "comet_model": checkpoint, "comet_error": "Not scored" if score is None else ""} for row, score in zip(translated, scores)]
            write(folder / "comet/scored.csv", list(scored[0]), scored)
            (folder / "comet/summary.json").write_text(json.dumps({"comet_model": checkpoint, "checkpoint": f"/cache/snapshots/revision/{checkpoint}.ckpt"}), encoding="utf-8")
            run.update(scored_csv="comet/scored.csv", comet_summary="comet/summary.json", comet_device="cpu")
        report = {"model": model, "status": "completed" if scores else "partial", "runs": [run],
                  "input_sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(), "input_segments": 3,
                  "comet_model": checkpoint, "max_tokens": max_tokens, "temperature": 0, "seed": 42,
                  "created_at_utc": created}
        path = folder / "report.json"
        path.write_text(json.dumps(report), encoding="utf-8")
        return path, report

    def test_default_cli_output_is_written_under_results(self):
        path, _ = self.workflow("tester_a", "A", [.5, .6, .7])
        with patch.object(comparison, "ROOT", self.root), redirect_stdout(io.StringIO()):
            self.assertEqual(comparison.main(["--input", str(path)]), 0)
        reports = list((self.root / "results").glob("comparison_*/report.html"))
        self.assertEqual(len(reports), 1)
        self.assertTrue(reports[0].with_name("comparison.json").is_file())

    def test_different_sampling_profiles_cannot_share_comparison_groups_or_heatmaps(self):
        first = self.workflow("tester_a", "A", [.5, .6, .7])
        second = self.workflow("tester_b", "B", [.4, .5, .6])
        first[1]["generation_settings"] = {"top_k": 20, "top_p": .85}
        second[1]["generation_settings"] = {"top_k": 40, "top_p": .85}
        report = comparison.build_comparison([first, second])
        self.assertEqual(len(report["groups"]), 2)
        self.assertEqual(len(report["heatmap_groups"]), 2)
        self.assertEqual({group["generation_settings"]["top_k"] for group in report["heatmap_groups"]}, {20, 40})

    def test_quality_ranks_use_shared_ids_and_keep_zero_scores(self):
        first = self.workflow("tester_a", "A", [.99, .5, None])
        second = self.workflow("tester_b", "B", [None, .6, 0])
        missing = self.workflow("tester_c", "C")
        result = comparison.build_comparison([first, second, missing])
        self.assertEqual(result["groups"][0]["common_scored_ids"], ["002"])
        a, b, c = result["entries"]
        self.assertGreater(a["statistics"]["mean_comet_score"], b["statistics"]["mean_comet_score"])
        self.assertEqual(a["statistics"]["quality_rank"], 2)
        self.assertEqual(b["statistics"]["quality_rank"], 1)
        self.assertIsNone(c["statistics"]["mean_comet_score"])
        self.assertIsNone(c["statistics"]["quality_rank"])
        self.assertEqual(b["statistics"]["min_comet_score"], 0)
        self.assertEqual(b["statistics"]["min_comet_score_ids"], ["003"])
        self.assertAlmostEqual(result["pairs"][0]["mean_delta"], -.1)
        self.assertEqual(result["pairs"][0]["wins_b"], 1)

    def test_different_inputs_prompts_checkpoints_or_token_limits_do_not_share_rankings(self):
        first = self.workflow("tester_a", "A", [.5, .6, .7])
        cases = [self.workflow("tester_b", "B", [.6, .7, .8], source="Changed"),
                 self.workflow("tester_c", "C", [.6, .7, .8], prompt="Different prompt"),
                 self.workflow("tester_d", "D", [.6, .7, .8], checkpoint="different_metric"),
                 self.workflow("tester_e", "E", [.6, .7, .8], max_tokens=1024)]
        result = comparison.build_comparison([first, *cases])
        self.assertEqual(len(result["groups"]), 5)
        self.assertEqual(result["pairs"], [])
        self.assertTrue(all(entry["statistics"]["quality_rank"] is None for entry in result["entries"]))

    def test_latest_discovery_and_explicit_selections(self):
        old = self.workflow("tester_old", "A", [.5, .6, .7], created="2026-12-15T12:00:00+00:00")
        new = self.workflow("tester_new", "A", [.6, .7, .8])
        other = self.workflow("tester_other", "B", [.6, .7, .8])
        self.assertEqual({path for path, _ in comparison.select_reports(self.root)}, {new[0], other[0]})
        self.assertEqual(len(comparison.select_reports(self.root, all_runs=True)), 3)
        explicit = comparison.select_reports(self.root, [old[0].parent, new[0]])
        self.assertEqual({path for path, _ in explicit}, {old[0], new[0]})

    def test_equivalent_datasets_with_different_row_order_are_aligned_by_id(self):
        first = self.workflow("tester_a", "A", [.5, .6, .7])
        second = self.workflow("tester_b", "B", [.6, .7, .8])
        snapshot = second[0].parent / "input.csv"
        with snapshot.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            fields, rows = reader.fieldnames, list(reader)
        with snapshot.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(reversed(rows))
        second[1]["input_sha256"] = hashlib.sha256(snapshot.read_bytes()).hexdigest()
        result = comparison.build_comparison([first, second])
        self.assertEqual(len(result["groups"]), 1)
        self.assertEqual(result["groups"][0]["common_scored_ids"], ["001", "002", "003"])
        self.assertAlmostEqual(result["pairs"][0]["mean_delta"], -.1)

    def test_disjoint_scored_ids_have_no_quality_ranking(self):
        first = self.workflow("tester_a", "A", [.5, None, None])
        second = self.workflow("tester_b", "B", [None, .6, None])
        result = comparison.build_comparison([first, second])
        self.assertEqual(result["groups"][0]["common_scored_ids"], [])
        self.assertEqual(result["pairs"][0]["shared_segments"], 0)
        self.assertIsNone(result["pairs"][0]["mean_delta"])
        self.assertTrue(all(entry["statistics"]["quality_rank"] is None for entry in result["entries"]))

    def test_snapshot_changes_and_external_artifacts_are_rejected(self):
        path, report = self.workflow("tester_a", "A", [.5, .6, .7])
        report["runs"][0]["translation_csv"] = "../outside.csv"
        with self.assertRaisesRegex(ValueError, "outside workflow"):
            comparison.build_comparison([(path, report)])
        report["runs"][0]["translation_csv"] = "translations/run.csv"
        (path.parent / "input.csv").write_text("id,category,source,reference\n001,ui,Changed,Reference\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            comparison.build_comparison([(path, report)])

    def test_same_model_id_with_different_checkpoint_revision_is_rejected(self):
        first = self.workflow("tester_a", "A", [.5, .6, .7])
        second = self.workflow("tester_b", "B", [.6, .7, .8])
        (second[0].parent / "comet/summary.json").write_text(json.dumps({"comet_model": "metric", "checkpoint": "/cache/snapshots/other/metric.ckpt"}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "different COMET checkpoint"):
            comparison.build_comparison([first, second])

    def test_prompts_on_one_model_are_ranked_using_their_own_shared_ids(self):
        first = self.workflow("tester_a", "A", [.99, .5, None], prompt="First prompt")
        second = self.workflow("tester_b", "A", [None, .6, 0], prompt="Second prompt")
        missing = self.workflow("tester_c", "A", prompt="Third prompt")
        result = comparison.build_comparison([first, second, missing])
        self.assertEqual(len(result["prompt_groups"]), 1)
        group = result["prompt_groups"][0]
        self.assertEqual(group["common_scored_ids"], ["002"])
        self.assertEqual(group["prompt_count"], 3)
        self.assertEqual(group["scored_prompts"], 2)
        a, b, c = result["entries"]
        self.assertTrue(all(entry["statistics"]["quality_rank"] is None for entry in result["entries"]))
        self.assertEqual(a["prompt_statistics"]["quality_rank"], 2)
        self.assertEqual(b["prompt_statistics"]["quality_rank"], 1)
        self.assertIsNone(c["prompt_statistics"]["quality_rank"])
        self.assertEqual(b["statistics"]["min_comet_score"], 0)
        self.assertNotIn("prompt_pairs", result)
        heatmap = result["heatmap_groups"][0]
        self.assertEqual(heatmap["metrics"]["comet"]["common_ids"], ["002"])
        self.assertEqual(heatmap["metrics"]["comet"]["values"][a["id"]], .5)
        self.assertEqual(heatmap["metrics"]["comet"]["values"][b["id"]], .6)
        self.assertIsNone(heatmap["metrics"]["comet"]["values"][c["id"]])
        destination = comparison.write_comparison(result, self.root / "results")
        with (destination.parent / "prompt_summary.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = [row for row in csv.DictReader(stream) if row["classification"] == "combined"]
        self.assertEqual([row["quality_rank"] for row in rows], ["2", "1", ""])
        self.assertEqual(len({row["instruction_sha256"] for row in rows}), 3)
        self.assertIn('value="prompts" selected', destination.read_text(encoding="utf-8"))
        self.assertNotIn("Paired prompt comparisons", destination.read_text(encoding="utf-8"))
        with (destination.parent / "heatmaps.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = [row for row in csv.DictReader(stream) if row["classification"] == "combined"]
        self.assertEqual([row["comet"] for row in rows], ["0.5", "0.6", ""])

    def test_repeated_identical_prompt_definitions_are_not_different_prompts(self):
        first = self.workflow("tester_a", "A", [.5, .6, .7])
        second = self.workflow("tester_b", "A", [.6, .7, .8])
        second[1]["runs"][0]["instruction_variant"] = "different_alias_same_text"
        result = comparison.build_comparison([first, second])
        self.assertEqual(result["prompt_groups"], [])
        self.assertNotIn("prompt_pairs", result)
        self.assertEqual(len(result["heatmap_groups"][0]["rows"]), 2)
        self.assertTrue(all(entry["prompt_group"] is None for entry in result["entries"]))

    def test_prompt_comparisons_require_matching_model_data_and_settings(self):
        first = self.workflow("tester_a", "A", [.5, .6, .7], prompt="First")
        others = [self.workflow("tester_b", "B", [.6, .7, .8], prompt="Second"),
                  self.workflow("tester_c", "A", [.6, .7, .8], prompt="Second", source="Changed"),
                  self.workflow("tester_d", "A", [.6, .7, .8], prompt="Second", max_tokens=1024),
                  self.workflow("tester_e", "A", [.6, .7, .8], prompt="Second", checkpoint="other")]
        result = comparison.build_comparison([first, *others])
        self.assertEqual(result["prompt_groups"], [])

    def test_unscored_prompts_keep_timing_comparisons_without_quality_ranks(self):
        first = self.workflow("tester_a", "A", prompt="First")
        second = self.workflow("tester_b", "A", prompt="Second")
        result = comparison.build_comparison([first, second])
        self.assertEqual(len(result["prompt_groups"]), 1)
        self.assertEqual(result["prompt_groups"][0]["scored_prompts"], 0)
        self.assertTrue(all(value is None for value in result["heatmap_groups"][0]["metrics"]["comet"]["values"].values()))
        for entry in result["entries"]:
            self.assertEqual(entry["statistics"]["avg_prompt_time_seconds"], 2)
            self.assertIsNone(entry["prompt_statistics"]["common_set_mean_comet"])

    def test_disjoint_prompt_scores_do_not_fall_back_to_unpaired_means(self):
        first = self.workflow("tester_a", "A", [.5, None, None], prompt="First")
        second = self.workflow("tester_b", "A", [None, .6, None], prompt="Second")
        result = comparison.build_comparison([first, second])
        self.assertEqual(result["prompt_groups"][0]["common_scored_ids"], [])
        self.assertEqual(result["heatmap_groups"][0]["metrics"]["comet"]["common_ids"], [])
        self.assertTrue(all(value is None for value in result["heatmap_groups"][0]["metrics"]["comet"]["values"].values()))
        self.assertTrue(all(entry["prompt_statistics"]["quality_rank"] is None for entry in result["entries"]))

    def test_prompt_groups_do_not_mix_checkpoint_revisions(self):
        first = self.workflow("tester_a", "A", [.5, .6, .7], prompt="First")
        second = self.workflow("tester_b", "A", [.6, .7, .8], prompt="Second")
        (second[0].parent / "comet/summary.json").write_text(json.dumps({"comet_model": "metric", "checkpoint": "/cache/snapshots/other/metric.ckpt"}), encoding="utf-8")
        result = comparison.build_comparison([first, second])
        self.assertEqual(result["prompt_groups"], [])
        self.assertTrue(any("separated by COMET checkpoint" in notice for notice in result["notices"]))

    def test_offline_export_keeps_source_files_and_escapes_untrusted_names(self):
        model = '</script><img src=x onerror="alert(1)">'
        first = self.workflow("tester_a", model, [.5, .6, .7])
        before = first[0].read_bytes()
        result = comparison.build_comparison([first])
        destination = comparison.write_comparison(result, self.root / "results")
        document = destination.read_text(encoding="utf-8")
        self.assertNotIn(model, document)
        self.assertIn("\\u003c/script\\u003e", document)
        self.assertIn('id="quality-chart"', document)
        self.assertIn('id="scatter-chart"', document)
        self.assertTrue((destination.parent / "assets/source_01/translations/run.csv").is_file())
        self.assertTrue((destination.parent / "assets/source_01/comet/scored.csv").is_file())
        self.assertEqual(first[0].read_bytes(), before)
        metadata = json.loads((destination.parent / "comparison.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["entries"][0]["model"], model)
        with (destination.parent / "segments.csv").open(encoding="utf-8-sig", newline="") as stream:
            self.assertEqual([row["id"] for row in csv.DictReader(stream)], ["001", "002", "003"])

    def test_prompt_catalog_contains_definitions_from_every_model_comparison_group(self):
        first = self.workflow("tester_a", "A", [.5, .6, .7], prompt="First translation instruction")
        second = self.workflow("tester_b", "B", [.5, .6, .7], prompt="Second <script>alert('example')</script> instruction")
        result = comparison.build_comparison([first, second])
        self.assertEqual(len(result["groups"]), 2)
        destination = comparison.write_comparison(result, self.root / "results")
        catalog = PromptCatalogParser()
        catalog.feed(destination.read_text(encoding="utf-8"))
        self.assertEqual(set(catalog.hashes), {entry["instruction_sha256"] for entry in result["entries"]})
        self.assertEqual(len(catalog.hashes), 2)
        self.assertNotIn("script", catalog.tags)
        self.assertIn(second[1]["runs"][0]["instruction_text"], "".join(catalog.text))

    def test_prompt_catalog_lists_identical_text_once_with_all_aliases(self):
        first = self.workflow("tester_a", "A", [.5, .6, .7])
        second = self.workflow("tester_b", "B", [.5, .6, .7])
        second[1]["runs"][0]["instruction_variant"] = "alternative_alias"
        result = comparison.build_comparison([first, second])
        destination = comparison.write_comparison(result, self.root / "results")
        catalog = PromptCatalogParser()
        catalog.feed(destination.read_text(encoding="utf-8"))
        self.assertEqual(len(catalog.hashes), 1)
        self.assertIn("basic / alternative_alias", "".join(catalog.text))


if __name__ == "__main__":
    unittest.main()
