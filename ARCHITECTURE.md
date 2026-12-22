# Project architecture

This project compares models translating English into Lithuanian. An OpenAI-compatible inference server generates translations; Python scores them against local reference translations and produces reports. Run separate benchmarks and compare saved workflows, or use `automated_benchmark.py` for a configured model/dataset matrix. LM Studio native model management remains optional.

![Project architecture: inputs, translation, scoring, reports and recovery](docs/architecture.svg)

[Open the architecture diagram](docs/architecture.svg). It is a standalone SVG that opens in a browser without a server or additional tools.

## Desktop entry point

The initial page is a feature guide with a quick-start walkthrough and navigation links. The sidebar title and Help menu reopen the same page. Guide navigation preserves existing workflow controls and open output tabs.

`src/gui_model_picker.py` attaches searchable selectors to primary and advanced model fields. Discovery runs on a daemon worker with the form's backend and credential variable, queues responses, and updates Tk through a cancellable timer. Request generations discard responses from closed/replaced pickers. Compatible mode lists exact `/v1/models` IDs without guessing loaded status, context, quantization or capabilities. Native mode filters language/vision models and retains downloaded-key versus loaded-instance selection. Choosing a row never loads/unloads a model. COMET checkpoint fields remain separate. Native-only controls are disabled when using a compatible backend.

`src/api_connection.py` supplies endpoint construction, bearer authentication, read-only catalog pagination and backend context. Roots, `/v1` bases and proxy prefixes are supported without duplicating version segments. CLI entry points establish scoped connection settings; child commands carry only backend and credential variable names. API keys are read from the environment, redacted in HTTP errors and excluded from saved payloads. Cross-origin redirects are rejected. The default backend is `openai`; `lmstudio` explicitly enables native endpoints. Compatible inference uses chat/legacy completions, with no native metadata probes or model-management mutations.

`prompts.json` is the editable prompt library. `src/prompt_catalog.py` validates IDs, defaults, source formats, and template placeholders and saves JSON atomically. `prompts.py` exposes compatible constants and registries backed by that data. `src/gui_prompt_editor.py` provides prompt selection and full-text create/edit/duplicate/remove operations, default controls, and a TildeOpen template editor. The main form reads the live catalog rather than a fixed list. Editor saves refresh workflow defaults and reject conflicting external edits.

New benchmark workflows and automated sessions freeze the library into a local `prompts.json` with an integrity hash. Translation commands receive that snapshot through `--prompts-file`, and recovery verifies and loads it before reconstructing requests. Existing module, input, template, and request-integrity checks stay in force. Comparison and portable HTML exports retain the snapshot. Editing the shared library therefore affects future runs while saved runs use their captured definitions.

History pagination applies search and category selection first, then displays 20 root items per page with every matching descendant retained. Changing search or category returns to page one; refresh clamps the current page if the history shrinks. Expansion survives page changes, and Collapse all clears saved expansion across pages.

`gui.py` launches a ttkbootstrap workspace. `src/gui_shell.py` owns permanent navigation and focused configuration, monitor, recent-run, comparison, model, and results pages. Results keeps tables and HTML reports in one tabbed viewer; Project files adds the underlying directory tree alongside that viewer. `src/desktop_gui.py` owns the shared controller, command lifecycle, browser actions, and file tabs. `src/gui_runtime.py` supplies bounded TXT/CSV/JSON/HTML text/source previews and shell subprocess execution. Commands run in a separate process group with stdout/stderr read on a worker thread; a queue delivers output to Tk's event loop. Force stop terminates the process tree, including nested workflow subprocesses. Workflow shortcuts use the current Python interpreter and the existing CLI scripts, preserving their configuration, checkpoints, and report behavior.

`src/gui_records.py` discovers automated-session, workflow, and comparison metadata, caches by modification time, resolves original dataset names from session manifests, and presents friendly model/status/date labels. `src/gui_history.py` builds and searches the tree: automated sessions contain comparisons and their workflows, comparisons contain source workflows, and workflows contain translation CSVs. Standalone comparisons and workflows appear alongside sessions. Category toggles choose all items, automated sessions, comparisons, or unique translation workflows; search retains ancestor context. Expansion state covers every nesting level, and Collapse all remains effective across refreshes. A workflow may belong to multiple comparisons; action selection removes duplicates. Relocated workflows resolve by unique timestamped folder names, with portable source snapshots as a read-only fallback for history actions. Large workflow/comparison reports are read through bounded headers rather than materializing their per-segment arrays. CSV table formatting selects useful columns and rounds display values; exact data remains in source and row details. `src/design_system.py` supplies the shared palette, typography, score/time precision, desktop theme, and portable report CSS. Historical HTML dashboards receive shared styling in the embedded reader without modifying their files. Opening or selecting an HTML tab expands the viewer in Results and Project files; Restore layout restores the surrounding controls.

`src/gui_html_reader.py` embeds a Windows WebView2 control through `tkwebview`. Native calls enter through a C-level Tcl command so Tk's thread state remains active when WebView2 pumps Windows messages; this prevents fatal re-entry during initialization and resizing. It loads the full file URL so CSS, images, JavaScript dashboards, and relative links retain their normal browser behavior. Readable text and original source remain separate bounded previews. A narrow JavaScript callback queues page metadata, find results, and local artifact-link requests; Tk handles those events on its own loop. CSV/JSON/TXT/Markdown/log links open in existing viewer tabs. Reader teardown cancels callbacks and explicitly disposes the native browser before destroying the Tk host. Missing native dependencies fall back to text/source and external browser viewing.

Desktop workflow definitions live in `src/gui_workflows.py`: each CLI has its own path selectors, value fields, action flags, and argument validation. `src/gui_workflow_controls.py` renders those definitions as input lists and an options tab. Multi-path arguments remain separate list entries through command quoting; comparison supports mixed workflow folders/report files and automation supports multiple dataset overrides. Changing a control rebuilds the command. Each workflow retains its own controls and draft while the app is open; navigation restores the relevant draft without sharing incompatible options. Custom shell commands execute independently of the prepared workflow command. The primary action stays outside the scrollable summary so it remains accessible in smaller windows.

`src/gui_search.py` provides cancellable 250 ms search debounce for history and CSV tables. History trees are cached by category until refresh. `src/gui_preferences.py` validates and atomically saves normal window size, maximized state, and table widths to a per-user JSON file. CSV column schemas identify width profiles, and tests provide isolated preference paths. Pending UI callbacks are cancelled during teardown. Comparison status uses captured source statuses; identifier columns retain their original text even when their names contain metric words.

`src/gui_defaults.py` resolves inherited values from literal project constants, experiment JSON, and saved reports/sessions without importing scoring packages or calling LM Studio. Fields retain separate display and override state: grey defaults remain populated but are omitted from CLI arguments, while explicit edits survive changes to the selected configuration. File contents are cached by modification time and size. JSON editors expose generation/retry options and configuration-only settings. Windows command quoting preserves JSON quotes and backslashes through PowerShell's native argument forwarding.

## The terms used in the code

| Term | Meaning |
| --- | --- |
| Source | English text sent to the translation model. |
| Reference | Expected Lithuanian translation from the dataset; used for scoring. |
| Classification | `normal` or `injection`, labeling the source text independently of category and instruction preset. Reports also provide Combined. |
| Prediction | Lithuanian text generated by the model. |
| Instruction | A translation prompt preset defined in `prompts.py`. |
| Instruction run | One model translating the entire selected dataset with one instruction. |
| Workflow | One timestamped benchmark folder containing the selected model's instruction runs, scores and reports. |
| Comparison | A separate report that combines saved workflows to compare models or instructions. |

One workflow uses one selected translation model. For example, 300 inputs and five instructions produce 1,500 translation requests, with a separate CSV per instruction. To compare four models, run four selected server IDs and compare their workflows, or configure automation. Instructions and requests execute sequentially.

## What happens during a benchmark

1. **Prepare the experiment.** `run_benchmark.py` validates the dataset, resolves the model and instruction choices, creates a workflow folder, and copies the input to `input.csv`. It records hashes of the snapshot and prompts, plus generation and scoring settings.

   Without `--instructions`, TildeOpen automatically gets its single reference template; other models get the configured `DEFAULT_INSTRUCTIONS` sequence. Explicit incompatible model/instruction combinations are rejected before creating a workflow.
2. **Generate translations.** It starts `translate.py` as a child process for each selected instruction. Before requests, `src/model_settings.py` captures compatible catalog metadata or optional native loaded configuration and atomically saves it alongside explicit request parameters in `*.model_settings.json`. Compatible catalogs do not verify loaded or effective sampling settings. Each CSV row becomes one request to the configured server. Regular Gemma uses chat; TranslateGemma uses its Jinja completion builder and TildeOpen its reference builder. Responses, errors and request times are checkpointed atomically with an adjacent request-state file. Recovery skips completed IDs/runs and appends settings observations without replacing earlier snapshots. Input, prompt, template and request integrity validation remains unchanged.
3. **Run COMET.** `score_workflow.py:score_workflow()` validates saved translations and reuses matching COMET outputs. It invokes `score_translations.py` in a child process for files that still need scores. The child loads a local COMET checkpoint through PyTorch and scores source/prediction/reference triples.
4. **Run SacreBLEU.** `score_sacrebleu.py:score_workflow()` runs directly in the benchmark process. It saves per-ID BLEU and chrF++ diagnostics and corpus scores, or reuses valid existing outputs. It needs no model weights.
5. **Produce reports.** Shared runtime code joins results by input ID and calculates completion, timing, score coverage, category scores, and placeholder/HTML preservation for Normal, Injection and Combined. `src/benchmark_reports.py` writes JSON, CSV and Markdown. `export_html.py` creates the portable HTML report and copies linked artifacts. Both HTML report types use `src/report_dashboard.py` for model navigation, classification tabs, four metric panels, summary cards and per-ID translation review; detailed tables/charts remain expandable.
6. **Compare experiments separately.** `compare_models.py` reads saved workflows and creates a new comparison folder under `results/` by default. Automated sessions create the comparison folder inside their own output folder. Comparison recalculates shared-ID lexical corpus scores, but does not rerun translation or COMET inference.

The normal scoring order is **COMET, then SacreBLEU, then reporting**. A COMET scoring failure can still leave usable lexical scores and a partial report. Ctrl+C stops the workflow; completed artifacts are retained for recovery.

`automated_benchmark.py` reads the compatible default `benchmark_config.json` (or another JSON), validates the experiment and freezes datasets/configuration. Jobs form model batches; `run_benchmark.main(... --translate-only)` generates their prompts, then `score_workflow.resume_workflow()` scores/reports locally before the next batch. Compatible mode leaves loading/routing to the server and records `server_managed`, without claiming unloading occurred. Optional `benchmark_config_lmstudio.json` retains native load-once/translate/unload/score sequencing and lifecycle receipts. Session progress is saved in `automation.json`; original configuration is `experiment_config.json`. Comparison uses the session's explicit workflow paths. Resume freezes the backend and request settings, validates artifacts and skips completed work. Old sessions without a backend remain native. Connection URLs, timeout and credential variable names may change during recovery; credentials themselves are never persisted.

New compatible profiles use temperature 0, seed 42, top-p 0.85 and presence/frequency penalties 0, with a 512-token default budget. Native defaults retain top-k/min-p/repeat-penalty extensions. Profiles support explicit nulls to omit unsupported sampling parameters, `max_completion_tokens` for chat reasoning models and `reasoning_effort`. Effective token budgets and payloads are frozen and fingerprinted; unsupported requests fail visibly instead of being silently rewritten. Native GUI declarations are labeled unverified and omitted from compatible snapshots. Historical resumes keep their original request profiles; comparison cohorts require matching profiles.

## What reaches the translation model

```mermaid
sequenceDiagram
    participant B as run_benchmark.py
    participant T as translate.py child process
    participant P as prompts.py
    participant L as OpenAI-compatible inference server
    participant F as Translation CSV
    B->>T: Snapshot, model, instruction and generation settings
    T->>P: Resolve instruction and source formatting
    P-->>T: Request content or TildeOpen template
    loop Each input ID
        T->>L: English source in model-specific request
        L-->>T: Prediction and finish reason, or request failure
        T->>F: Save ID, source, reference, prediction, time and error
    end
    T-->>B: Exit code; saved rows remain available
    Note over B,F: After all instruction runs, score saved translations and generate reports
```

Regular Gemma, Qwen and EuroLLM use `/v1/chat/completions`: the instruction is a system message and the source is a user message, formatted by LM Studio. Injection-resistant presets encode the source as JSON data. Only TranslateGemma uses the custom Jinja `/v1/completions` path, with the chosen instruction and source rendered locally through `templates/gemma_prompt.jinja`. LM Studio receives the finished `prompt` string and applies no additional template on this endpoint. TildeOpen also uses `/v1/completions`, through its separate reference builder in `translate_tildeopen.py`.

`src/api_retries.py` wraps translation API calls with bounded retries for connection failures and transient HTTP statuses (408, 429, 500, 502, 503, 504). New runs allow two retries with exponential backoff capped at ten seconds; the policy is frozen in workflow/settings snapshots. Valid model responses that fail output checks are not retried automatically. The append-only `*.request_attempts.jsonl` journal records starts, finishes and waits independently of row checkpoints. Per-ID and aggregate history counters retain previous recovery attempts, while each CSV row's elapsed time measures its currently retained response including retries. Model-management mutations are not retried automatically.

New TranslateGemma workflows snapshot the Jinja template under their own `templates/`, record its hash and request format, and use that frozen file for every instruction run and resume. Comparison exports copy the template and validate its hash. Regular Gemma uses chat without this custom template. Saved regular Gemma completion runs and TranslateGemma chat runs require a new workflow rather than mixing formats. Prompt-comparison cohorts keep the request format/template hash constant within a model.

Dataset reference translations and `data/glossary.csv` are not automatically inserted into translation requests. The glossary is supporting project data; automatic terminology enforcement is not part of the current pipeline. TildeOpen's built-in example belongs to its prompt template and is separate from dataset references.

## Entry points: which command to use

Use the project's virtual environment explicitly from PowerShell. A folder argument for scoring recovery needs `--workflow`.

| Goal | Command |
| --- | --- |
| Benchmark and compare models/datasets from `benchmark_config.json` | `.\.venv\Scripts\python.exe automated_benchmark.py` |
| Resume the full automated session | `.\.venv\Scripts\python.exe automated_benchmark.py --resume results/YOUR_AUTOMATION` |
| List advertised server model IDs | `.\.venv\Scripts\python.exe model_manager.py list` |
| Generate translations, score them and create reports | `.\.venv\Scripts\python.exe run_benchmark.py` |
| Save a multi-prompt translation phase for later scoring | `.\.venv\Scripts\python.exe run_benchmark.py --translate-only` |
| Translate a CSV without scoring | `.\.venv\Scripts\python.exe translate.py --input data/sample.csv` |
| Resume translations, then scoring and reports | `.\.venv\Scripts\python.exe run_benchmark.py --resume results/YOUR_WORKFLOW` |
| Resume a standalone translation CSV | `.\.venv\Scripts\python.exe translate.py --input data/sample.csv --output results/translations.csv` |
| Recover COMET, then run/reuse SacreBLEU and refresh reports | `.\.venv\Scripts\python.exe score_workflow.py --workflow results/YOUR_WORKFLOW` |
| Run/recover only BLEU and chrF++, then refresh reports | `.\.venv\Scripts\python.exe score_sacrebleu.py --workflow results/YOUR_WORKFLOW` |
| Compare saved workflows | `.\.venv\Scripts\python.exe compare_models.py` |
| Export an existing Markdown report again | `.\.venv\Scripts\python.exe export_html.py --input results/YOUR_WORKFLOW/report.md` |

Without an explicit workflow, scoring recovery discovers standalone `results/tester_*/report.json` and nested automation job reports. The comparator defaults to the latest workflow **per model**, including automated jobs. HTML export also discovers both layouts. The automation's own comparison explicitly selects all reports from its session, so it retains multiple datasets per model. CLI options are documented in [README.md](README.md).

`score_translations.py` is the lower-level COMET CSV scorer. `score_sacrebleu.py --input PATH` is the corresponding standalone lexical scorer. These CSV modes write scoring artifacts; workflow recovery also updates the surrounding reports.

## How recovery differs from a fresh benchmark

```mermaid
flowchart TD
    A[Existing workflow: snapshot, report.json and translation CSVs]
    A --> R[run_benchmark.py --resume]
    R --> T[Skip completed translations; retry missing or failed IDs]
    T <--> L[Inference server for remaining requests]
    T --> D
    A --> B[score_workflow.py CLI: resume_workflow]
    A --> C[score_sacrebleu.py CLI]
    B --> D[Run or reuse COMET outputs]
    D --> E[Run or reuse BLEU and chrF++ outputs]
    C --> E
    E --> F[Recalculate statistics and create updated reports]
```

Scoring-only recovery uses saved translations without contacting the inference server. Translation recovery uses the same saved input/model/prompts/settings and calls the server only for missing, failed or unfinished rows; it then continues through both scoring stages and reporting. Matching score artifacts are reused; changed translation CSVs invalidate their scores. Workflow recovery backs up `report.json`; earlier translation backups, score artifacts and HTML exports are retained. Run recovery after the original workflow has stopped so that two processes do not write the same report.

`src/translation_resume.py` validates input/request fingerprints and saved IDs, holds an OS output lock, and saves each result by atomically replacing the CSV. Locks are released on process termination. A malformed final record can be retried after backing up the file; earlier corruption is rejected. `.state.json` stores the requested model, format/variant, token limit and fingerprints. `--retry-completed` regenerates every row with the same settings, retaining the previous output as a backup. Older CSVs without state can be checked only against their saved row metadata; see the README for that limitation.

The names are easy to confuse: **`score_workflow.py:score_workflow()` handles the COMET stage only**. The same file's **`resume_workflow()` coordinates COMET, SacreBLEU and reporting**. `run_benchmark.py` calls the two scoring stages itself. `score_sacrebleu.py:score_workflow()` handles lexical scoring only.

## Module responsibilities

| File | Responsibility |
| --- | --- |
| [`run_benchmark.py`](run_benchmark.py) | Experiment orchestration, instruction ordering, settings and stage execution. |
| [`prompts.py`](prompts.py) | Prompt registry, source encoding, completion examples and TildeOpen template. |
| [`translate.py`](translate.py) | Dataset reading, compatible/native model selection, request execution and translation CSV writing. |
| [`translate_tildeopen.py`](translate_tildeopen.py) | TildeOpen completion request builder and direct translation entry point; reuses the main translation runner. |
| [`translate_gemma.py`](translate_gemma.py) | TranslateGemma-only completion builder and direct entry point; compiles Jinja once per run and reuses the shared translation/checkpoint runner. |
| [`templates/gemma_prompt.jinja`](templates/gemma_prompt.jinja) | TranslateGemma turn tokens and insertion points for the selected instruction and source text. |
| [`score_workflow.py`](score_workflow.py) | Workflow validation, COMET cache/recovery, score attachment and full scoring-recovery entry point. |
| [`score_translations.py`](score_translations.py) | Local COMET loading/inference and individual CSV scoring outputs. |
| [`score_sacrebleu.py`](score_sacrebleu.py) | BLEU/chrF++ calculation, signatures, output validation/cache and standalone lexical recovery. |
| [`src/benchmark_runtime.py`](src/benchmark_runtime.py) | Child-process execution/logging, alignment, statistics and report finalization. |
| [`src/translation_resume.py`](src/translation_resume.py) | Durable translation checkpoints, request-state validation, output locks, backups and recovery of a truncated tail. |
| [`src/api_connection.py`](src/api_connection.py) | Shared compatible URLs, backend context, environment-based bearer authentication, error redaction and catalog pagination. |
| [`src/model_settings.py`](src/model_settings.py) | Compatible catalog/native metadata capture, explicit request parameters, atomic settings histories and report formatting. Missing metadata does not block explicit-model inference. |
| [`model_manager.py`](model_manager.py) | Native v1 model listing, load-setting validation, load/unload/readiness checks, observed settings and lifecycle receipts. No Python inference SDK is needed. |
| [`automated_benchmark.py`](automated_benchmark.py) | JSON experiment validation, session snapshots/progress, translation batches grouped by model/load settings, scoring recovery and session-specific comparison. |
| [`benchmark_config.json`](benchmark_config.json) | Compatible default experiment: model IDs, datasets, prompts, request settings, retries and scoring. |
| [`benchmark_config_lmstudio.json`](benchmark_config_lmstudio.json) | Optional native LM Studio experiment with local loading and unloading settings. |
| [`src/api_retries.py`](src/api_retries.py) | Transient translation API retries, bounded backoff, durable per-call journal and history counters. |
| [`src/benchmark_reports.py`](src/benchmark_reports.py) | Report schema, column explanations, progress JSON and final Markdown/CSV rendering. |
| [`export_html.py`](export_html.py) | Markdown-to-HTML export, benchmark charts and portable artifact copying. |
| [`compare_models.py`](compare_models.py) | Workflow selection, model/prompt grouping, shared-ID comparisons, ranks and comparison data exports. |
| [`src/comparison_heatmaps.py`](src/comparison_heatmaps.py) | Model × prompt heatmap cohorts, matrix-wide common inputs and metric aggregation. |
| [`src/comparison_report.py`](src/comparison_report.py) | Comparison HTML tables, model × prompt heatmaps and interactive SVG charts using browser JavaScript. |
| [`src/report_dashboard.py`](src/report_dashboard.py) | Shared report layout and browser rendering for saved benchmark/comparison data, plus a single-benchmark adapter using shared-ID heatmap calculations. No model names, prompt lists, example translations or measured values come from the mockup. |
| [`src/csv_io.py`](src/csv_io.py) | Shared structural CSV validation. |
| [`src/classification.py`](src/classification.py) | Validates source labels, selects classified subsets and preserves unlabeled historical rows as unclassified. |
| [`src/html_preservation.py`](src/html_preservation.py) | Exact HTML tag/attribute sequence extraction for preservation checks. |

This is a set of Python CLI tools with shared modules and files on disk. There is no application database or continuously running Python web backend. A configured local/remote API provides inference; generated HTML reports run locally in a browser.

## Files and data contracts

```text
data/
  sample.csv                         Default dataset
  test_set.csv                       Full translation test dataset
  template.csv                       Dataset template
  glossary.csv                       Supporting terminology
results/tester_<timestamp>/
  input.csv                          Exact input snapshot
  templates/gemma_prompt.jinja        Frozen TranslateGemma completion template, when applicable
  translations/                      One translation CSV per instruction run
    *.state.json                     Input/request fingerprints and saved generation settings
    *.model_settings.json            Model metadata, loaded configuration and request parameters captured before each translation attempt
    translation_backups/             Prior CSV/state files retained during retries
  comet/scoring_<timestamp>/         COMET CSVs and summary metadata
  sacrebleu/                         BLEU/chrF++ CSVs and summary metadata
  logs/                              Dependency/translation/COMET logs and report backups
  report.json                        Workflow progress, settings and per-ID statistics
  summary.csv                        One statistics row per instruction run and classification scope
  report.md                          Human-readable results and column guide
  html_report_<unique-id>/           HTML report and copied assets; short names avoid Windows path-length failures
results/automated_<timestamp>/
  automation.json                   Frozen configuration, jobs, lifecycle events, progress and comparison path
  inputs/                            One frozen input CSV per configured dataset
  model_management/                  Observed load settings and API receipts per model-load attempt
  workflows/NNN/tester_<timestamp>/   Each job's usual benchmark folder, including its reports and recoverable artifacts
  comparison_<timestamp>/            This session's portable comparison, with the files listed below
results/comparison_<timestamp>/      Default standalone comparison output
  report.html                        Model and prompt comparison views
  summary.csv                        Model comparison statistics and ranks
  prompt_summary.csv                 Prompt comparison statistics and ranks
  heatmaps.csv                       Common-set model-by-prompt values and coverage counts
  segments.csv                       Per-ID scores, timing and errors
  comparison.json                    Full comparison data and metadata
  assets/                            Copies of selected source artifacts
```

The new dataset schema is `id,classification,category,source,reference`. All five headers are required for new translation runs; classification must be exactly `normal` or `injection`. Category is an independent topic or attack subtype. A benchmark requires nonempty references. IDs must be unique and are kept as strings, including leading zeros. Older snapshots without classification remain readable for recovery/comparison; their rows contribute only to Combined and are never inferred to be normal. Existing snapshots are not modified when the source datasets are labeled.

Translation CSVs retain the input texts and add the model, prompt format/instruction, prediction, finish reason, elapsed seconds and error. Scoring CSVs preserve translation columns and add `comet_score,comet_model,comet_error` or `bleu_score,chrfpp_score,sacrebleu_error`. Summary JSON files retain scoring configuration and input fingerprints for validation and reuse.

Classification is retained throughout saved results but is not sent to LM Studio. COMET inference runs once per usable translation; the report aggregates its segment scores independently for each class. BLEU and chrF++ corpus scores are recalculated for each subset. Combined scores are recalculated from all segments, not averaged from the class means. Per-class timings come from segment measurements; whole-process wall time is available only for Combined. Empty subsets remain unavailable.

`report.json` acts as the persisted workflow checkpoint. Final statistics contain every expected ID, including missing results. Missing scores remain null/blank; they are not assigned zero. Incomplete generations and translation errors are excluded from quality scoring. A successful response means a complete, nonempty result, not a correct translation.

## How to read the comparison

Model groups hold the dataset, instruction, COMET model ID, output token limit, temperature and seed constant. Prompt groups hold the model and dataset/settings constant while comparing different instruction text. Recorded COMET checkpoint revisions and SacreBLEU signatures are checked for compatibility.

The Source classification selector updates all comparison tables, ranks, heatmaps and charts for Normal, Injection or Combined, each with its own common IDs. Classification is part of the dataset fingerprint and alignment checks. Comparison summary/heatmap CSVs have one row per run and scope; per-ID CSVs retain each row's actual classification. The JSON root is Combined, with Normal/Injection under `classification_views`. Benchmark JSON uses `statistics.by_classification` for the subsets.

Quality comparisons use shared scored IDs so that entries are compared on the same examples. COMET and lexical metrics have independent shared sets. BLEU and chrF++ corpus scores are recomputed from the shared texts, never averaged from sentence scores. Coverage is shown alongside quality; an unscored entry remains visible but unranked for that metric.

Both comparison views show ten charts: quality, distribution and quality-versus-request-time for each of COMET, BLEU and chrF++, plus average request time. COMET and lexical scores have separate axes. Filters update the charts; shared sets and ranks continue to use the full comparison group.

Four model × prompt heatmaps replace the paired prompt table. They show COMET, chrF++, BLEU and average request time across every model/prompt in a compatible cohort. Each metric uses a common ID set across the whole matrix; timing uses common successful translations with measured durations. Unscored entries remain unavailable. Cohorts separate incompatible datasets, checkpoint revisions and generation settings; lexical signatures are validated separately. Heatmaps retain the full cohort when the detailed charts/tables are filtered. Repeated runs stay on separate numbered model rows. Full-precision matrix values and counts are exported to `heatmaps.csv`.

## Local services, devices and development

| Component | Where it runs | Device / external dependency |
| --- | --- | --- |
| Translation model | Configured OpenAI-compatible API; local default `http://127.0.0.1:1234` | The server controls loading and model settings; optional native LM Studio integration exposes local controls. |
| COMET | Python/PyTorch, separate from LM Studio | CPU by default; optional CUDA. Checkpoint/encoder/tokenizer files may download initially; cached/local offline operation is supported. |
| BLEU and chrF++ | Local SacreBLEU Python library | CPU; no model download or LM Studio server needed. |
| Reports and comparisons | Python generation, then browser HTML/JavaScript | Offline report viewing; share the complete export folder to retain artifact links. |

To change prompt behavior, start in `prompts.py`. For requests and output handling, start in `translate.py` or the TildeOpen builder. For statistics and report columns, start in the two `src/benchmark_*` modules; for comparison charts, start in `src/comparison_report.py`. Keep this guide and the diagram aligned when adding or moving pipeline stages.

Run the regression suite with `.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v`. It uses temporary files, deterministic inference substitutes and real local SacreBLEU calculations; no active LM Studio server or COMET checkpoint is required. See [README.md](README.md) for installation, options and troubleshooting.
