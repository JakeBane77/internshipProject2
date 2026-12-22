"""Exercise the prompt editor against isolated JSON libraries."""

import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import prompts
import run_benchmark
import translate_tildeopen
from src.desktop_gui import BenchmarkApp
from src.prompt_catalog import load_catalog, save_catalog


class PromptEditorTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.catalog = self.root / "prompts.json"
        save_catalog(self.catalog, prompts.CATALOG)
        self.context = prompts.use_catalog(self.catalog)
        self.context.__enter__()
        self.app = BenchmarkApp(self.root, preferences_path=self.root / "gui.json")
        self.errors = []
        self.app.report_callback_exception = lambda *error: self.errors.append(error)
        self.app.show_page("run")
        self.editor = self.app.controls.choose_prompts()

    def tearDown(self):
        try:
            self.app.destroy()
            self.context.__exit__(None, None, None)
            self.assertEqual(self.errors, [])
        finally:
            self.temporary.cleanup()

    def test_create_edit_select_and_remove_updates_gui_cli_and_json(self):
        editor = self.editor
        editor.new_prompt()
        editor.alias.set("my_prompt")
        editor.name.set("My Lithuanian prompt")
        editor.description.set("A custom translation instruction")
        editor.text.insert("1.0", "Translate into Lithuanian. Preserve Ąžuolas and {name}.")
        editor.default.set(True)
        self.assertTrue(editor.save_prompt(), editor.error.get())
        document = load_catalog(self.catalog)
        self.assertIn("my_prompt", document["default_instructions"])
        self.assertIn("Ąžuolas", self.catalog.read_text(encoding="utf-8"))
        self.assertIn("my_prompt", self.app.prompt_variables)
        editor.clear_selection()
        editor.toggle_selected("my_prompt")
        editor.apply_selection()
        self.app._update_configuration()
        self.assertEqual(self.app.controls.instruction_selection(), ["my_prompt"])
        self.assertTrue(self.app.prompt_variables["my_prompt"].get())
        self.assertIn("my_prompt", self.app.command.get("1.0", "end"))
        editor = self.app.controls.choose_prompts()
        editor.load_prompt("my_prompt")
        defaults = list(editor.document["default_instructions"])
        editor.text.delete("1.0", "end")
        editor.text.insert("1.0", "Edited translation instruction.")
        self.assertTrue(editor.save_prompt(), editor.error.get())
        self.assertEqual(load_catalog(self.catalog)["default_instructions"], defaults)
        self.assertEqual(run_benchmark.resolve_instruction("my_prompt"), ("my_prompt", "Edited translation instruction."))
        with patch("src.gui_prompt_editor.messagebox.askyesno", return_value=True):
            editor.remove_prompt()
        self.assertNotIn("my_prompt", load_catalog(self.catalog)["presets"])
        self.assertNotIn("my_prompt", self.app.prompt_variables)
        self.assertIn("Select at least one", self.app.validation.get())
        editor.use_defaults()
        self.app._update_configuration()
        self.assertEqual(self.app.controls.instruction_selection(), list(prompts.DEFAULT_INSTRUCTIONS))

    def test_duplicate_validation_and_template_editing_preserve_input_semantics(self):
        editor = self.editor
        editor.load_prompt("injection_resistant")
        before = list(editor.document["default_instructions"])
        editor.duplicate_prompt()
        alias = editor.alias.get()
        self.assertTrue(editor.save_prompt(), editor.error.get())
        self.assertEqual(run_benchmark.resolve_instruction(alias)[0], alias)
        self.assertEqual(editor.document["default_instructions"], before)
        data = self.catalog.read_bytes()
        editor.text.delete("1.0", "end")
        self.assertFalse(editor.save_prompt())
        self.assertEqual(self.catalog.read_bytes(), data)
        editor.dirty = False
        editor.load_prompt(alias)
        editor.template_text.delete("1.0", "end")
        editor.template_text.insert("1.0", "Missing placeholder")
        self.assertFalse(editor.save_template())
        self.assertEqual(self.catalog.read_bytes(), data)
        editor.template_text.delete("1.0", "end")
        editor.template_text.insert("1.0", "English: {source}\nLithuanian:")
        self.assertTrue(editor.save_template())
        _, payload = translate_tildeopen.build_request("tildeopen-30b", "Hello", "completion", 128)
        self.assertEqual(payload["prompt"], "English: Hello\nLithuanian:")

    def test_editor_rejects_external_overwrite_and_debounces_search(self):
        editor = self.editor
        editor.query.set("strict")
        editor.search.flush()
        self.assertEqual(editor.tree.get_children(), ("strict_json",))
        document = deepcopy(editor.document)
        document["presets"]["professional"]["description"] = "External edit"
        save_catalog(self.catalog, document)
        editor.name.set("Changed title")
        self.assertFalse(editor.save_prompt())
        self.assertIn("changed outside", editor.error.get())
        self.assertEqual(load_catalog(self.catalog)["presets"]["professional"]["description"], "External edit")

    def test_selected_json_library_drives_gui_defaults_and_cli_arguments(self):
        self.editor.destroy()
        alternate = deepcopy(prompts.CATALOG)
        alternate["presets"]["alternate"] = {"title": "Alternate prompt", "text": "A different translation instruction.",
                                               "source_format": "raw", "description": "Another library"}
        alternate["default_instructions"] = ["alternate"]
        path = self.root / "alternate.json"
        save_catalog(path, alternate)
        picker = self.app.controls.pickers["--prompts-file"]
        picker.add([str(path)])
        self.assertIn("alternate", self.app.prompt_variables)
        self.assertEqual(self.app.controls.instruction_selection(), ["alternate"])
        self.assertIn(str(path), self.app.command.get("1.0", "end"))
        self.app.show_page("compare")
        self.app.show_page("run")
        self.assertEqual(self.app.controls.catalog_path(), path)
        self.assertEqual(self.app.controls.instruction_selection(), ["alternate"])
        editor = self.app.controls.choose_prompts()
        self.assertEqual(editor.path, path)
        editor.destroy()
        self.app.controls.pickers["--prompts-file"].add([str(self.root / "missing.json")])
        self.assertTrue(self.app.validation.get())
        self.app._update_configuration()
        self.app.controls.pickers["--prompts-file"].clear()
        self.assertEqual(self.app.controls.catalog_path(), self.catalog)
        self.assertEqual(self.app.validation.get(), "")


if __name__ == "__main__":
    unittest.main()
