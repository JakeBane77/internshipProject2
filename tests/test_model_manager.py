"""Exercise native model lifecycle and configuration without actual model weights."""

import copy
import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import model_manager


class FakeModelAPI:
    def __init__(self):
        self.records = [
            {"key": key, "type": "llm", "quantization": {"name": quant}, "max_context_length": 4096,
             "loaded_instances": []}
            for key, quant in (("qwen/qwen3-4b-2507", "Q8_0"), ("eurollm-9b-instruct@q5_k_m", "Q5_K_M"), ("other", "Q4_K_M"))]
        self.records.append({"key": "embedding", "type": "embedding", "loaded_instances": [{"id": "embedding", "config": {}}]})
        self.trace = []
        self.fail_unload = False

    def loaded(self):
        return [i for record in self.records if record["type"] == "llm" for i in record["loaded_instances"]]

    def request(self, url, payload=None, timeout=None):
        if url.endswith("/api/v1/models"):
            return {"models": copy.deepcopy(self.records)}
        if url.endswith("/load"):
            self.trace.append(("load", payload["model"]))
            record = next(r for r in self.records if r["key"] == payload["model"])
            settings = {key: value for key, value in payload.items() if key not in ("model", "echo_load_config")}
            record["loaded_instances"] = [{"id": record["key"], "engine": "llama.cpp", "config": settings}]
            return {"instance_id": record["key"], "status": "loaded", "load_config": settings, "load_time_seconds": .01}
        if url.endswith("/unload"):
            self.trace.append(("unload", payload["instance_id"]))
            if self.fail_unload:
                raise RuntimeError("Unload failed")
            for record in self.records:
                record["loaded_instances"] = [i for i in record["loaded_instances"] if i["id"] != payload["instance_id"]]
            return {"instance_id": payload["instance_id"]}
        raise AssertionError(url)


class ModelManagerTests(unittest.TestCase):
    def setUp(self):
        self.api = FakeModelAPI()
        for target in ("model_manager.request_json", "src.model_settings._get_json"):
            patched = patch(target, side_effect=self.api.request)
            patched.start(); self.addCleanup(patched.stop)
        silent = redirect_stdout(io.StringIO())
        silent.__enter__(); self.addCleanup(silent.__exit__, None, None, None)
        self.manager = model_manager.ModelManager(poll_interval=0)

    def test_loading_applies_settings_unloads_language_models_and_preserves_embeddings(self):
        self.api.records[2]["loaded_instances"] = [{"id": "other", "config": {"context_length": 512}}]
        receipt = self.manager.load("eurollm-9b-instruct@q5_k_m", {"context_length": 2048, "flash_attention": False})
        self.assertEqual(self.api.trace[:2], [("unload", "other"), ("load", "eurollm-9b-instruct@q5_k_m")])
        self.assertEqual(receipt["settings"]["server"]["load_settings"], {"context_length": 2048, "flash_attention": False})
        self.assertEqual(receipt["settings"]["server"]["model"]["quantization"]["name"], "Q5_K_M")
        self.assertTrue(self.api.records[3]["loaded_instances"])
        self.manager.cleanup()
        self.assertEqual(self.api.loaded(), [])
        self.assertEqual(self.manager.owned_instances, set())

    def test_invalid_load_options_and_missing_models_do_not_unload_anything(self):
        for settings in ({"context_length": -1}, {"context_length": True}, {"flash_attention": "yes"}, {"gpu_ratio": 1}, {"context_length": 8192}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                self.manager.load("qwen/qwen3-4b-2507", settings)
        with self.assertRaises(ValueError):
            self.manager.load("missing")
        self.assertEqual(self.api.trace, [])

    def test_reloading_selected_model_applies_changed_settings_without_unloading_other_models(self):
        self.api.records[0]["loaded_instances"] = [{"id": "qwen/qwen3-4b-2507", "config": {"context_length": 512}}]
        self.api.records[2]["loaded_instances"] = [{"id": "other", "config": {}}]
        self.manager.load("qwen/qwen3-4b-2507", {"context_length": 1024}, replace_loaded=False)
        self.assertEqual(self.api.trace[:2], [("unload", "qwen/qwen3-4b-2507"), ("load", "qwen/qwen3-4b-2507")])
        self.assertTrue(self.api.records[2]["loaded_instances"])

    def test_failed_readiness_still_leaves_an_instance_that_cleanup_can_release(self):
        with patch.object(self.manager, "_wait", side_effect=RuntimeError("Readiness failed")):
            with self.assertRaises(RuntimeError):
                self.manager.load("qwen/qwen3-4b-2507")
        self.assertTrue(self.manager.owned_instances)
        self.manager.cleanup()
        self.assertEqual(self.api.loaded(), [])

    def test_unload_is_idempotent_and_requires_no_second_post(self):
        receipt = self.manager.load("qwen/qwen3-4b-2507")
        self.manager.unload(receipt["instance_id"])
        self.assertEqual(self.manager.unload(receipt["instance_id"])["status"], "already_unloaded")
        self.assertEqual(sum(event[0] == "unload" for event in self.api.trace), 1)

    def test_default_load_applies_exposed_gui_settings_and_labels_inherited_ones(self):
        receipt = self.manager.load("qwen/qwen3-4b-2507")
        config = receipt["load_response"]["load_config"]
        self.assertEqual(config["physical_batch_size"], 128)
        self.assertEqual(config["parallel"], 1)
        self.assertEqual(config["context_checkpoints"], 32)
        self.assertEqual(config["lazy_mode"], "auto")
        self.assertFalse(config["speculative_draft_mtp"])
        declared = receipt["settings"]["server"]["inherited_defaults"]
        self.assertEqual(declared["cpu_thread_pool_size"], 8)
        self.assertEqual(declared["reasoning_budget"], 0)
        self.assertNotIn("cpu_thread_pool_size", config)
        self.assertIn("not applied or verified", receipt["settings"]["server"]["inherited_defaults_note"])

    def test_unload_waits_for_server_state_instead_of_using_a_fixed_delay(self):
        receipt = self.manager.load("qwen/qwen3-4b-2507")
        existing = self.manager.loaded_instances()
        with patch.object(self.manager, "loaded_instances", side_effect=[existing, existing, []]) as poll:
            self.manager.unload(receipt["instance_id"])
        self.assertEqual(poll.call_count, 3)
