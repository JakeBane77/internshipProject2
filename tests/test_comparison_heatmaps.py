"""Heatmaps must use common inputs across models and prompts without pooling runs."""

import csv
import unittest

import compare_models as comparison
from src.comparison_heatmaps import build_heatmaps
import test_cross_comparison as fixtures


class HeatmapTests(unittest.TestCase):
    def setUp(self):
        self.fixtures = fixtures.CrossComparisonTests()
        self.fixtures.setUp()
        self.addCleanup(self.fixtures.doCleanups)

    def test_quality_uses_whole_matrix_common_ids_not_per_prompt_means(self):
        cases = [self.fixtures.workflow("a_first", "A", [.99, .2, .9], prompt="First"),
                 self.fixtures.workflow("a_second", "A", [None, .3, .8], prompt="Second"),
                 self.fixtures.workflow("b_first", "B", [.8, .4, None], prompt="First"),
                 self.fixtures.workflow("b_second", "B", [.5, .6, .7], prompt="Second")]
        report = comparison.build_comparison(cases)
        self.assertEqual(len(report["heatmap_groups"]), 1)
        group = report["heatmap_groups"][0]
        self.assertEqual(group["metrics"]["comet"]["common_ids"], ["002"])
        self.assertEqual(list(group["metrics"]["comet"]["values"].values()), [.2, .3, .4, .6])
        self.assertNotEqual(report["entries"][0]["statistics"]["common_set_mean_comet"], .2)
        self.assertEqual(len(group["rows"]), 2)
        self.assertEqual(len(group["prompts"]), 2)
        self.assertTrue(all(len(row["cells"]) == 2 for row in group["rows"]))
        self.assertNotIn("prompt_pairs", report)

    def test_execution_time_uses_shared_successful_ids_and_preserves_zero_seconds(self):
        cases = [self.fixtures.workflow("first", "A", [.5, .6, .7]),
                 self.fixtures.workflow("second", "B", [.5, None, .7])]
        for index, (path, _) in enumerate(cases):
            for name in ("translations/run.csv", "comet/scored.csv"):
                target = path.parent / name
                with target.open(encoding="utf-8-sig", newline="") as stream:
                    reader = csv.DictReader(stream)
                    fields, rows = reader.fieldnames, list(reader)
                for row, seconds in zip(rows, (0, 10, 4)):
                    row["elapsed_seconds"] = str(seconds)
                if index == 1:
                    rows[1]["finish_reason"] = "length"
                with target.open("w", encoding="utf-8-sig", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)
        report = comparison.build_comparison(cases)
        timing = report["heatmap_groups"][0]["metrics"]["execution_time"]
        self.assertEqual(timing["common_ids"], ["001", "003"])
        self.assertEqual(list(timing["values"].values()), [2, 2])
        self.assertFalse(timing["higher_is_better"])
        self.assertAlmostEqual(report["entries"][0]["statistics"]["avg_prompt_time_seconds"], 14 / 3)

    def test_repeated_model_prompt_entries_get_extra_rows_and_are_not_averaged(self):
        cases = [self.fixtures.workflow("a_first", "A", [.1, .1, .1]),
                 self.fixtures.workflow("a_repeat", "A", [.9, .9, .9]),
                 self.fixtures.workflow("b_first", "B", [.5, .5, .5])]
        report = comparison.build_comparison(cases)
        group = report["heatmap_groups"][0]
        self.assertEqual([row["label"] for row in group["rows"]], ["A (1)", "A (2)", "B"])
        self.assertEqual(len({entry_id for row in group["rows"] for entry_id in row["cells"].values()}), 3)
        self.assertEqual([round(value, 1) for value in group["metrics"]["comet"]["values"].values()], [.1, .9, .5])

    def test_changed_generation_settings_and_checkpoint_revisions_have_separate_cohorts(self):
        first = self.fixtures.workflow("first", "A", [.5, .6, .7], prompt="First")
        limit = self.fixtures.workflow("limit", "B", [.5, .6, .7], prompt="Second", max_tokens=1024)
        report = comparison.build_comparison([first, limit])
        self.assertEqual(len(report["heatmap_groups"]), 2)
        entries = report["entries"]
        entries[1]["comparison_settings"] = dict(entries[0]["comparison_settings"])
        entries[1]["checkpoint_identity"] = "different_revision"
        groups = build_heatmaps(entries, [])
        self.assertEqual(len(groups), 2)
        self.assertTrue(all(len(group["entry_ids"]) == 1 for group in groups))

    def test_unscored_cells_do_not_erase_intersection_and_zero_scores_are_measurements(self):
        first = self.fixtures.workflow("first", "A", [0, 0, 0])
        missing = self.fixtures.workflow("missing", "B", prompt="Second")
        report = comparison.build_comparison([first, missing])
        quality = report["heatmap_groups"][0]["metrics"]["comet"]
        self.assertEqual(quality["common_ids"], ["001", "002", "003"])
        self.assertEqual(list(quality["values"].values()), [0, None])
        self.assertEqual(quality["eligible_entries"], 1)

    def test_incompatible_lexical_signatures_disable_only_lexical_heatmaps(self):
        cases = [self.fixtures.workflow("first", "A", [.5, .6, .7]),
                 self.fixtures.workflow("second", "B", [.5, .6, .7])]
        entries = comparison.build_comparison(cases)["entries"]
        for index, entry in enumerate(entries):
            entry["sacrebleu_configuration"] = {"signature": index}
            for segment in entry["segments"]:
                segment.update(bleu_score=50, chrfpp_score=60)
        notices = []
        group = build_heatmaps(entries, notices)[0]
        self.assertEqual(len(group["metrics"]["comet"]["common_ids"]), 3)
        for name in ("bleu", "chrfpp"):
            self.assertEqual(group["metrics"][name]["common_ids"], [])
            self.assertTrue(all(value is None for value in group["metrics"][name]["values"].values()))
        self.assertTrue(notices)


if __name__ == "__main__":
    unittest.main()
