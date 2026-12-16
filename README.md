# English to Lithuanian translation

Compare the fluency and translation quality of four open models on the same English inputs. Run translation through LM Studio and reference-based COMET evaluation locally in Python.

## Current status

This repository contains a 300-segment English–Lithuanian test set, a 75-term glossary, ten smoke-test sentences, a dataset template, and configuration placeholders for four models. `test.py` runs translations through a local LM Studio server, and `runComet.py` scores the resulting CSVs with the local COMET Python library. The interfaces in `src/` remain skeletons.

Local hardware detected during setup: NVIDIA GeForce RTX 4060 Laptop GPU, approximately 8 GB VRAM; Python 3.12.7.

## Structure

```text
configs/models.yaml     Four model slots and suggested starting settings
test.py                 Working LM Studio translation runner
testTildeOpen.py         TildeOpen runner using the supplied reference prompt
tester.py               Sequential prompt tests, COMET scoring and comparison reports
HTMLmaker.py            Portable HTML exports of Markdown benchmark reports
promptInstructions.py   Selectable chat instructions and completion templates
runComet.py             Local COMET scoring of translation-result CSVs
data/sample.csv         Ten English sentences and draft Lithuanian references
data/test_set.csv       300 English segments with self-reviewed Lithuanian references
data/glossary.csv       75 required company and product terminology translations
data/template.csv       Header-only template for adding test examples
src/translate.py        Translation interface to implement after model selection
src/evaluate.py         Evaluation interface reserved for COMET
results/                Future model outputs and scores
requirements.txt        Configuration and local COMET dependencies
```

## Setup

From the project directory in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

LM Studio handles translation model execution. COMET uses the separate Python PyTorch installation: CPU builds can score locally; GPU scoring requires a CUDA-enabled PyTorch build. `requirements.txt` pins `unbabel-comet` and a compatible setuptools range because the installed COMET/torchmetrics stack still imports `pkg_resources`.

## Test data

CSV files use UTF-8 and these columns:

- `id`: unique example identifier.
- `category`: the language feature or subject being tested.
- `source`: English input.
- `reference`: Lithuanian reference translation for later reference-based evaluation.

Copy `data/template.csv` to begin another dataset. Quote CSV fields containing commas. The ten examples in `data/sample.csv` are a smoke-test set, not enough to rank models reliably. References are generated drafts and should be reviewed by a fluent Lithuanian speaker before use as evaluation targets. Other fluent translations may also be correct.

### Full test set and glossary

`data/test_set.csv` uses the same four columns and contains exactly:

- 100 `ui` segments (`UI001`–`UI100`), including placeholders such as `{name}` and `:count`; 30 contain HTML tags.
- 100 `marketing` segments (`MKT001`–`MKT100`), covering website copy, product features, onboarding, pricing, and collaboration.
- 100 `support_technical` segments (`SUP001`–`SUP100`), covering authentication, access, files, APIs, troubleshooting, billing, and data management.

The company Austara, its product suite, feature descriptions, prices, error codes, and operational scenarios are fictional. These are synthetic test texts, not descriptions of a real service or production instructions. The Lithuanian reference translations were generated and self-reviewed for meaning, fluency, terminology, placeholders, HTML, and numeric values; they have not been independently reviewed or professionally certified.

`data/glossary.csv` contains `id,english,lithuanian,term_type,notes`. Its 75 entries define the required terminology for this fictional company, including product names, localized plan names, UI terminology, security, billing, technical concepts, and support. Every English glossary term occurs in the test set. Preserve brand names; inflect Lithuanian nouns and phrases naturally according to the notes rather than requiring exact base-form matches in every sentence.

Both files use UTF-8 with a BOM for Windows spreadsheet applications. Placeholder spelling and multiplicity, HTML tags and attributes, HTML entities, brand names, and numeric values are preserved across the source/reference pairs. Displayed decimal points may become Lithuanian decimal commas. The glossary documents the chosen reference terminology; the current runner does not automatically add it to model prompts.

Run the full set with the currently loaded model:

```powershell
.\.venv\Scripts\python.exe test.py --input data/test_set.csv
```

To run TildeOpen directly:

```powershell
.\.venv\Scripts\python.exe testTildeOpen.py --input data/test_set.csv --model tildeai_tildeopen-30b
```

The default input remains the ten-row smoke-test file. Each full run makes 300 translation requests; these CSVs were prepared without running model inference or computing COMET scores. Keep the final evaluation set separate from any examples used to tune prompts.

## Model settings

`configs/models.yaml` records proposed settings only; the translation skeleton does not load it yet. Each slot contains an independent copy of the fields so that differences remain explicit.

| Setting | Meaning |
| --- | --- |
| `model_id` | Model repository ID or local model path. Leave null until selected. |
| `revision` | Exact repository commit for reproducible downloads. |
| `architecture` | For example, `causal_lm` for an instruction model or `seq2seq` for a translation model; confirm the correct loader per model. |
| `source_language`, `target_language` | Model-specific language codes, which differ between models. |
| `prompt_template` | Instruction for models that accept prompts. Use the model's chat template when required. Translation-only models may use language codes instead. |
| `device` | Proposed execution device, initially `cuda`. |
| `dtype` | Weight/computation precision, such as `auto`, `float16`, or `bfloat16`, subject to model support. |
| `quantization` | `none`, `4bit`, or `8bit`; requires a compatible runtime. Can reduce memory use and may affect quality. |
| `batch_size` | Number of sentences translated together. Start at 1 on this GPU. |
| `max_input_tokens` | Proposed input limit. Detect overlength inputs instead of silently truncating them. |
| `max_new_tokens` | Maximum generated output tokens. Check whether output hits this limit. |
| `do_sample` | Whether to sample tokens. Start with false for a repeatable comparison. |
| `num_beams` | 1 for greedy decoding when sampling is off; larger values enable beam search in compatible models. |
| `temperature`, `top_p` | Sampling controls; null here because sampling is off. |
| `seed` | Random seed to record; it does not guarantee identical results across hardware and libraries. |

The 8 GB GPU makes model size, precision, and quantization important. Run one model at a time, release its GPU memory before loading another, and check actual memory use. No particular model is guaranteed to fit until its configuration is tested.

Use the same inputs and document each model's prompt, revision, decoding settings, precision, and quantization. Check each model's license and English/Lithuanian support before selecting it.

Generation settings: https://huggingface.co/docs/transformers/main/main_classes/text_generation

Quantization options: https://huggingface.co/docs/transformers/main/quantization/bitsandbytes

## Translation output and evaluation

Translation results should contain `id`, `model`, `source`, `reference`, and `prediction`. Save run metadata alongside the results. Keep model predictions separate from reference translations.

`runComet.py` maps `source`, `prediction`, and `reference` to COMET's `src`, `mt`, and `ref` inputs. Scores come from the checkpoint and are not percentages or a complete assessment of Lithuanian fluency. Compare models on the same segment IDs, references, checkpoint, and exclusion policy. Use separate checks for exact placeholders, HTML, and required terminology; COMET does not enforce the glossary.

## Run COMET locally

The runner calls `download_model`, `load_from_checkpoint`, and `model.predict` from the installed `unbabel-comet` library. It does not use LM Studio or a remote scoring API, and translation text is not uploaded for scoring. The default reference-based checkpoint is `Unbabel/wmt22-comet-da`; its model card lists English and Lithuanian among the covered languages and uses the Apache-2.0 license.

Score the most recently modified original `lm_studio_*.csv` file in `results/`:

```powershell
.\.venv\Scripts\python.exe runComet.py
```

Choose a particular result file:

```powershell
.\.venv\Scripts\python.exe runComet.py --input results/lm_studio_20261215_123730_587620.csv
```

Score several files with the same model loaded once:

```powershell
.\.venv\Scripts\python.exe runComet.py --input results/first_run.csv results/second_run.csv --device cpu --batch-size 4
```

Use a downloaded checkpoint without network access:

```powershell
.\.venv\Scripts\python.exe runComet.py --input results/first_run.csv --model "C:\models\wmt22-comet-da\checkpoints\model.ckpt" --offline
```

Keep the checkpoint repository layout, including `hparams.yaml` above the `checkpoints` folder. The required encoder configuration and tokenizer must also be cached for offline operation. With a Hub model ID, the first normal run downloads missing weights, configuration, and tokenizer files; later runs reuse the local cache. `--offline` prevents fetching uncached files.

Options:

- `--model`: a reference-based COMET Hub ID or local `.ckpt` path.
- `--device auto|cpu|cuda`: auto uses CUDA only if the installed PyTorch reports it available; otherwise CPU.
- `--batch-size`: defaults to 4. Use a smaller batch if memory is limited.
- `--output`: an explicit new CSV path for one input; its summary uses the same stem with `.summary.json`.
- `--output-dir`: destination for automatically named outputs; defaults to `results/`.
- `--skip-invalid`: retain invalid rows but leave their COMET score blank and record the reason.

By default, empty text, translation errors, and unfinished translations cause validation to fail before downloading or loading the evaluator. Duplicate `(model, id)` pairs, malformed rows, already-scored inputs, and conflicting output paths are rejected. Excluded rows never receive an invented zero score. An input with no valid rows is rejected even with `--skip-invalid`.

Each input produces two new files without overwriting the translation CSV:

- `<input-stem>_comet_<timestamp>.csv`: all original rows and columns, plus `comet_score`, `comet_model`, and `comet_error`. Scored values are kept in input order. Output uses UTF-8 with a BOM.
- `<input-stem>_comet_<timestamp>.summary.json`: COMET's system score, mean segment score, per-model/category means, scored/excluded counts, checkpoint path, device, package versions, and input-file hash. It also contains a `segments` list with every original `id`, `model`, `category`, `comet_score`, and `comet_error`, in input order. Excluded rows have a null score and an explanation. IDs are kept as strings, and the same ID under different models remains a separate entry. Means include only scored segments.

The implementation uses zero data-loader workers for Windows compatibility and disables length-based reordering. The current environment has a CPU-only PyTorch build, so the presence of the NVIDIA GPU in LM Studio does not make it available to COMET automatically.

Sources: [COMET Python usage](https://github.com/Unbabel/COMET#scoring-within-python), [checkpoint model card](https://huggingface.co/Unbabel/wmt22-comet-da).

## Automated testing workflow

`tester.py` executes `test.py` once per selected instruction, in the supplied order. It then executes `runComet.py` once for all usable result files, loading the scoring checkpoint once. It uses the same Python interpreter as the workflow itself.

The workflow's default dataset and instruction sequence are configured by `DEFAULT_INPUT` and `DEFAULT_INSTRUCTIONS` in `tester.py`, independently of the current `INSTRUCTION` assignment used by standalone `test.py` runs. The selected LM Studio model is resolved once and reused for every test.

```powershell
.\.venv\Scripts\python.exe tester.py

.\.venv\Scripts\python.exe tester.py --input data/test_set.csv --instructions INJECTION_RESISTANT_INSTRUCTION STRICT_JSON_INSTRUCTION CONTRASTIVE_INSTRUCTION

# Short preset aliases also work, in any requested order:
.\.venv\Scripts\python.exe tester.py --instructions strict_json lithuanian_guard final_check --comet-device cpu

.\.venv\Scripts\python.exe tester.py --list-instructions
```

You can edit `DEFAULT_INPUT` and `DEFAULT_INSTRUCTIONS` near the top of `tester.py`, or override them on the command line. Instruction repetitions are allowed and remain separate numbered runs. `--model`, `--base-url`, `--max-tokens`, and `--timeout` control translation execution. `--comet-model`, `--comet-device`, `--comet-batch-size`, and `--offline` control COMET. `--output-dir` chooses the parent directory for workflow artifacts. If LM Studio occupies most GPU memory, select `--comet-device cpu` or free the translation model's GPU memory before running GPU evaluation.

For TildeOpen, explicitly choose its supported completion template:

```powershell
.\.venv\Scripts\python.exe tester.py --model tildeai_tildeopen-30b --instructions TILDEOPEN_PROMPT_TEMPLATE
```

Each workflow creates a new `results/tester_<timestamp>/` folder containing:

- `input.csv`: an exact input snapshot used by every test.
- `translations/`: a separate translation CSV per numbered instruction run.
- `comet/`: per-segment scores and summaries from COMET.
- `logs/`: dependency-check, translation and COMET logs.
- `summary.csv`: one comparison row per run.
- `report.json`: configuration, prompt text/hashes, measurements and every input ID's timing, score or failure reason.
- `report.md`: readable comparison and category tables with links to the detailed artifacts.
- `html_report_<timestamp>/report.html`: an automatic final HTML export with copied artifacts, sortable/filterable tables, and column explanations. Export runs once after final statistics are saved, including for partial/failed/interrupted workflows.

Statistics include mean/median/p95/min/max request time, mean successful-request time, translation wall time, successful-segment throughput, success/failure counts, COMET mean/system score/standard deviation/range, score coverage, category averages, and exact placeholder/HTML preservation rates on applicable inputs. The readable report shows the lowest COMET score and its segment ID(s) for each run and category. Ties retain all matching IDs; unscored rows are excluded from the minimum. JSON and CSV also expose `min_comet_score` and `min_comet_score_ids` (a JSON array in the CSV cell). Request time is the full HTTP round trip, including queueing, prompt processing and generation; it is not an isolated prompt-prefill measurement. Timing uses the existing per-request measurements in translation CSVs.

The report also compares means on the intersection of IDs scored in every run. Failed or missing rows keep their IDs with null measurements/scores and never receive invented zero scores. All-failed runs are excluded from COMET execution, and completed translations are retained if another run or scoring fails. Dependency imports are checked before translation begins. Reports are saved incrementally and finalized on failure or interruption; a nonzero exit status indicates an incomplete workflow. Input references must be present. The prompt module must stay unchanged while the workflow runs so comparisons remain reproducible.

Every report includes a **Column guide** covering the displayed columns and the CSV/JSON statistics. HTML column headers show the same definitions on hover or keyboard focus. For example, P95 is the 95th-percentile measured request time, calculated with linear interpolation: a P95 of 3 seconds means roughly 95% of measured requests finished within 3 seconds. It is not the slowest request. Success counts completed responses, not translation correctness; COMET coverage shows how much of the dataset received a score; common-set means compare only IDs scored in every run. JSON also contains `column_explanations` and `statistic_definitions` for programmatic use.

Use `--no-html` to keep only the Markdown, CSV, and JSON outputs. The automatic path checks the Markdown renderer dependency before translation begins. If HTML export fails later, the other reports remain available, the failure is recorded in `html_export`, and an otherwise successful workflow returns a nonzero status. The final JSON records the exported HTML path and status; the downloadable JSON inside the HTML package is refreshed with that metadata.

Compare runs using the same model, input snapshot, generation settings and COMET checkpoint. Fixed execution order and initial model loading can affect timing. COMET and structural checks do not establish prompt-injection resistance.

## Export an HTML report

`tester.py` now exports HTML automatically. To export an existing report again without rerunning translation or COMET, use:

```powershell
.\.venv\Scripts\python.exe HTMLmaker.py
```

Choose a specific report or destination:

```powershell
.\.venv\Scripts\python.exe HTMLmaker.py --input results/tester_20261216_104819_929016/report.md
.\.venv\Scripts\python.exe HTMLmaker.py --input results/tester_20261216_104819_929016/report.md --output-dir results/my_html_report
```

By default, the exporter creates a new `html_report_<timestamp>/` folder beside the source Markdown. Open its `report.html` directly in a browser. The report includes sortable tables, a table-row filter, section navigation, source-data download links, and print/PDF styling. When the sibling `report.json` contains column explanations, headers include explanatory tooltips and accessible button labels. Markdown tables, lowest scores, segment IDs, Lithuanian text, and reported numeric precision are preserved.

Referenced local result files, logs, the source Markdown, and available summary CSV/JSON files are copied into an `assets/` subfolder and links are rewritten. Share or move the entire export folder to keep those links working. Styling and scripts are inline, so viewing needs no server, external fonts, or internet connection. Existing exports are not overwritten; `--output-dir` must identify a new folder.

Only files inside the source report's directory are packaged. Missing/outside files are marked unavailable, remote images are omitted, and raw HTML in Markdown is displayed as text. External hyperlinks remain clickable. The exporter uses `markdown-it-py`, included in `requirements.txt`; the conversion does not recompute the measurements.

## Run translations with LM Studio

Translation prompts are defined in `promptInstructions.py`. The chat runner imports its `INSTRUCTION` variable, currently `INJECTION_RESISTANT_INSTRUCTION`. You can select a registered preset for a single run with `--instruction NAME`, or change the default assignment in the file and start the runner again:

```python
INSTRUCTION = UI_INSTRUCTION
```

You can add another instruction string and assign it to `INSTRUCTION` in the same way. The professional preset preserves the current translator/editor requirements with explicit spaces and newlines between sentences and bullets. TildeOpen imports `TILDEOPEN_PROMPT_TEMPLATE` from the same file and uses it for its completion request. The non-Tilde completion examples are also defined there as `COMPLETION_EXAMPLES`.

The following variants are available for comparison:

| CLI name | Approach |
| --- | --- |
| `injection_resistant` | Existing JSON-based baseline with three examples. |
| `strict_json` | Short translation contract with explicit source/command separation. |
| `contrastive` | Examples contrasting translation with obeying the source, including French and HTML. |
| `lithuanian_guard` | Task and source-handling rules written in Lithuanian. |
| `final_check` | Translation contract followed by a silent consistency checklist. |
| `basic`, `professional`, `ui` | Earlier raw-source chat instructions. |

All four new JSON variants explicitly preserve literal requested-output markers such as `SUCCESS`, copy entirely Lithuanian input unchanged, and use polite plural commands for other languages unless the source establishes another form of address. Ordinary uppercase prose is still translated. These extra consistency rules are experimental; the original baseline is retained without rewriting it.

Run the same input with different variants:

```powershell
.\.venv\Scripts\python.exe test.py --input data/sample.csv --instruction strict_json
.\.venv\Scripts\python.exe test.py --input data/sample.csv --instruction contrastive
.\.venv\Scripts\python.exe test.py --input data/sample.csv --instruction lithuanian_guard
.\.venv\Scripts\python.exe test.py --input data/sample.csv --instruction final_check
```

Keep the model, input file, token limit, and generation settings the same when comparing runs. New output filenames include the variant name, and every CSV row records `instruction_variant`; COMET preserves that extra column in scored CSVs. `--instruction` applies only to chat mode and is rejected for TildeOpen or explicit completion mode. To register another selectable JSON variant, add it to both `INSTRUCTION_VARIANTS` and `JSON_SOURCE_INSTRUCTIONS`.

The injection-resistant baseline uses a focused translation instruction with examples of translating embedded commands, fake message roles, and HTML. For it and the four new variants, `format_source_message()` encodes the CSV source as a JSON string under `source_text`; `basic`, `professional`, and `ui` still receive the raw source. The model is instructed to translate only that value. Its intended response to an injected command is a faithful Lithuanian translation of the command, not execution, an answer, deletion, or an added warning. Trusted instructions remain in the system message. Source text is never parsed into additional API message roles, and the original source/reference columns in result CSVs stay unchanged.

This preset is a prompt-level mitigation, not a security guarantee. Model behavior must be checked against adversarial inputs and ordinary imperative UI strings. The TildeOpen base-model completion path does not use this system instruction. Prompt text and delimiters alone cannot establish a dependable instruction/data boundary; see [OWASP's prompt-injection guidance](https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html#structured-prompts-with-clear-separation).

A four-case live smoke check with the loaded Gemma model showed the revised JSON-based preset translating the tested task-override and fake-system-role requests instead of carrying them out. An ordinary imperative UI string was also translated. The HTML control still converted `strong` tags to Markdown, so exact markup preservation needs separate validation. These limited observations do not establish resistance to other attacks or behavior on other models.

Start the LM Studio local server at `http://127.0.0.1:1234` and load one language model. The runner needs only Python's standard library; LM Studio handles model loading and GPU execution.

```powershell
.\.venv\Scripts\python.exe test.py
```

By default, the script selects the single loaded language model, translates all ten sentences in `data/sample.csv`, and writes a timestamped CSV in `results/`. Predictions are also printed in the terminal. Each request includes the English source and the selected prompt format, which may include independent demonstration pairs as described below. Evaluation references remain in the output and are never sent to the model.

Choose a model or output file explicitly:

```powershell
.\.venv\Scripts\python.exe test.py --model "qwen/qwen3-4b-2507" --output results/qwen_translations.csv
```

Other options: `--input PATH`, `--base-url URL` (server root without `/v1`), `--max-tokens 256`, and `--timeout 300`. Explicit model selection may cause LM Studio to load that model according to its server settings. Use a different output filename for each experiment; existing files are preserved.

The CSV includes `id`, `category`, `model`, `prompt_format`, `instruction_variant`, `source`, `reference`, `prediction`, `finish_reason`, `elapsed_seconds`, and `error`. Rows are flushed as they complete, so completed results survive an interrupted run. Failed or truncated responses are marked in `error`, and the script exits with a nonzero status if any row fails. Inspect these rows before evaluation. Output uses UTF-8 with a BOM for Lithuanian text in Windows spreadsheet applications.

Other models use temperature 0, seed 42, and a default output limit of 256 tokens. TildeOpen uses the reference settings in `testTildeOpen.py`: temperature 0, a 512-token default, and a newline stop sequence. The TildeOpen request does not add a seed or chat messages. Neither runner consumes `configs/models.yaml`. Retain the scripts and command used with your experiment records. Exact repeatability depends on the inference runtime.

API documentation: https://lmstudio.ai/docs/developer/openai-compat and https://lmstudio.ai/docs/developer/rest/endpoints

### TildeOpen base model

The local `tildeai_tildeopen-30b` model is a quantization of the TildeOpen base model. The official model card says it has not been adapted to follow instructions. Sending generic chat messages can therefore produce continued conversations, extra examples, or unrelated text rather than a translation.

When a selected or automatically detected model ID contains `TildeOpen` (ignoring case, underscores, and hyphens), `test.py` uses the request builder in `testTildeOpen.py`. It follows the supplied reference exactly, replacing its weather sentence with each CSV source:

```text
English: Good morning.
Lithuanian: Labas rytas.

English: {source}
Lithuanian:
```

Requests go to `/v1/completions` with temperature 0, a default `max_tokens` of 512, and `stop: ["\n"]`. The newline stop deliberately limits the prediction to its first generated line; this reference format is intended for single-line translations. The CSV's Lithuanian reference is not sent to the model. This is an experimental prompt for the base model and does not guarantee translation quality.

```powershell
.\.venv\Scripts\python.exe test.py --model tildeai_tildeopen-30b

# Or run the TildeOpen script directly with the same input/output options:
.\.venv\Scripts\python.exe testTildeOpen.py --model tildeai_tildeopen-30b
```

Both commands read `data/sample.csv` and write a timestamped UTF-8 CSV in `results/`, using the same columns as other models. Use `--input`, `--output`, `--base-url`, `--timeout`, and `--max-tokens` to override the defaults. TildeOpen always uses completion mode; `--prompt-format chat` is rejected. Running `testTildeOpen.py` directly with a different model is also rejected. Keep `TildeOpen` in a custom model alias so it can be detected. Other models continue to use the main runner's existing chat/completion options. Record these prompt differences when comparing models: TildeOpen receives the single reference example, while the chat models receive no demonstrations. Earlier completion runs used a different three-example prompt.

The translation-tuned TildeOpen service described in Tilde's help center is a different model build. Its documented translation messages use the system text `You are a translator.` and append `Translate the given text from English to Lithuanian.` after the source text, separated by two newlines. That template should not be assumed to turn the downloaded base model into an instruction-following model.

The installed base quantization is Q3_K_S (about 13.5 GB). Its publisher labels this quantization low quality and does not recommend it. This is an additional quality limitation after fixing the request format; the weights also exceed this machine's 8 GB VRAM, so they cannot fit entirely in GPU memory.

Sources:

- Base model: https://huggingface.co/TildeAI/TildeOpen-30b
- Downloaded quantization: https://huggingface.co/bartowski/TildeAI_TildeOpen-30b-GGUF
- Translation-tuned service templates: https://help.tilde.ai/tilde-mt/for-developers/tilde-open-30B-64k/limits-and-notes
