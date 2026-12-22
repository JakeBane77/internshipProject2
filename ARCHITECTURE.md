# Project architecture

The project is a file-based Python application with desktop and CLI entry points. A configured inference server produces translations; Python scores saved outputs locally and exports reports. There is no application database or continuously running Python web backend.

For setup and commands, see [README.md](README.md). The diagram shows orchestration, the external server, saved artifacts and recovery:

![Translation benchmark architecture](docs/architecture.svg)

## Execution model

| Term | Meaning |
| --- | --- |
| Instruction run | One model translating a dataset with one prompt variant. |
| Workflow | One model/dataset benchmark containing selected instruction runs, scores and reports. |
| Automated session | A configured model/dataset matrix with one workflow per job and a session comparison. |
| Comparison | An export assembled from saved workflows; it performs no translation or COMET inference. |

A single benchmark follows these stages:

1. **Prepare.** `run_benchmark.py` validates the dataset and selections, creates a timestamped workflow, freezes input and prompt library, and records generation/scoring configuration. TranslateGemma also freezes its Jinja template.
2. **Translate.** It starts `translate.py` as a child process per instruction. Each source produces an independent request. Request settings and available model metadata are captured before translation; each result is checkpointed with its ID, prediction, timing and diagnostics.
3. **Score.** `score_workflow.score_workflow()` validates/reuses COMET artifacts or invokes `score_translations.py` in a child process. `score_sacrebleu.score_workflow()` calculates or reuses BLEU/chrF++ in the parent process. Lexical scoring can continue when COMET fails.
4. **Report.** `src/benchmark_runtime.py` joins artifacts by input ID and calculates statistics. `src/benchmark_reports.py` writes JSON/CSV/Markdown; `export_html.py` creates an offline HTML package with linked assets.

Instructions and translation requests execute sequentially. COMET's scoring batch size does not batch inference-server requests.

`automated_benchmark.py` validates experiment JSON, freezes datasets/configuration and groups jobs by model/load settings. Compatible mode leaves loading to the server and translates/scores each batch. Native LM Studio mode loads once per batch, translates its datasets/prompts, unloads, then scores the workflows. Failed native cleanup prevents scoring and the next load. After processing jobs, comparison uses their explicit report paths, preserving multiple datasets and repeated runs.

## Connections and request construction

`src/api_connection.py` provides scoped backend/authentication settings, URL construction and paginated compatible model discovery. CLI entry points establish connection context; child commands receive backend and credential-variable names. GUI discovery workers establish their own context before requesting models.

| Backend | Catalog and metadata | Mutations |
| --- | --- | --- |
| `openai` | `/v1/models`; absent load configuration stays unavailable. | No native load/unload calls or native metadata probes. |
| `lmstudio` | Native `/api/v1/models`, with v0 fallback for metadata on older servers. | Native model load/unload, readiness polling and lifecycle receipts. |

Server roots, `/v1` bases and proxy prefixes are supported. Credentials are read from the selected environment variable, excluded from payload/checkpoint data and redacted in HTTP errors. Cross-origin redirects are rejected. The backend name identifies API capabilities; `openai` does not imply a hosted OpenAI connection.

`translate.py` selects the request builder from the model ID and requested format:

- Chat models, including regular Gemma, use `/v1/chat/completions`. The chosen instruction is a system message and source is a user message; JSON presets wrap source as `source_text`.
- TranslateGemma uses a locally compiled Jinja template and `/v1/completions`. The template receives the instruction and formatted source.
- TildeOpen uses its reference completion template and newline stop. Its automatic instruction selection is separate from the chat preset list.

Dataset references, classification/category labels and glossary entries are not automatically inserted into requests. Output text is read from the endpoint's completion choice. Empty, refused, errored or unfinished outputs remain diagnostic results and are excluded from quality scoring.

`src/model_settings.py` validates/applies generation profiles. Null values omit parameters; chat profiles can replace `max_tokens` with `max_completion_tokens`. Frozen profiles are not silently changed on API errors. Metadata capture is read-only and optional: snapshots distinguish sent parameters, observed native load configuration and unverified legacy GUI declarations. Missing/null optional metadata is safe to render in reports.

`src/api_retries.py` retries temporary transport failures and selected transient HTTP statuses using bounded backoff. The append-only request journal records starts, finishes and waits separately from retained translation rows. Output validation failures and native management mutations are not automatically retried.

## Prompts and recovery

[prompts.json](prompts.json) is the editable source for preset definitions, defaults, source formats, completion examples and the TildeOpen template. `src/prompt_catalog.py` validates and atomically saves it. `prompts.py` provides the compatible registry, formatting functions and legacy constants.

New workflows and sessions freeze the library and record its integrity hash. Translation subprocesses receive the frozen path. Recovery reconstructs the saved request and verifies input, prompt, template and request fingerprints before reusing outputs. Live prompt edits affect future experiments; frozen artifacts are not rewritten to bypass validation. Older unfinished runs may also require their original code/prompt definitions.

`src/translation_resume.py` owns per-output OS locks, atomic CSV/state replacement, request fingerprints, backups and recovery of an incomplete final record. Earlier CSV corruption is rejected. Completed rows are skipped; changed translations invalidate corresponding scoring caches.

| Recovery entry point | Work performed |
| --- | --- |
| `run_benchmark.py --resume` | Remaining translations, scoring and report refresh. |
| `automated_benchmark.py --resume` | Remaining jobs using frozen session settings, then session comparison. |
| `score_workflow.py --workflow` | COMET recovery, lexical scoring and reports, without translation requests. |
| `score_sacrebleu.py --workflow` | Lexical scoring and reports only. |

The distinction inside `score_workflow.py` matters: `score_workflow()` is the COMET stage; `resume_workflow()` coordinates both scoring stages and finalization. Benchmark orchestration invokes the stages directly.

Matching score artifacts are validated and reused. Recovery retains prior reports, scores and translation backups. Historical sessions without a backend field use native LM Studio behavior. Backend changes are disallowed on automation resume; supported connection overrides and command examples are documented in the README.

## Desktop application

`gui.py` launches a ttkbootstrap/Tk workspace. `src/gui_shell.py` builds navigation and focused pages; `src/desktop_gui.py` owns the shared controller, file tabs and command lifecycle. Workflow forms in `src/gui_workflows.py` map controls to supported CLI arguments. `src/gui_workflow_controls.py` and `src/gui_defaults.py` separate inherited display values from explicit overrides and preserve per-workflow drafts.

`src/gui_runtime.py` executes quoted commands in a separate process group and reads stdout/stderr on a worker thread. A queue delivers updates to Tk's event loop. Custom shell commands use an independent editor/execution path. Force stop terminates the child process tree.

Model discovery in `src/gui_model_picker.py` runs on a daemon worker. Cancellable timers deliver results; generation IDs discard stale replies after closing/reopening a picker. Selecting a model changes the form without loading it. `src/gui_prompt_editor.py` edits the JSON library with validation and conflict checks.

History discovery and presentation are split between `src/gui_records.py` and `src/gui_history.py`: sessions contain comparisons/workflows, workflows contain translation CSVs, and standalone items remain visible. Search/category filtering precedes 20-root-item pagination. `src/gui_table_filters.py` handles CSV predicates; `src/gui_search.py` debounces queries. User preferences in `src/gui_preferences.py` persist normal window size, maximized state and column widths separately from results.

`src/gui_html_reader.py` embeds Windows WebView2 through `tkwebview`. Preserve its native Tcl/C call bridge: it maintains Tk's thread state when WebView2 pumps Windows messages during initialization/resizing. Native callbacks queue bounded events; Tk handles them on its own thread. Teardown cancels timers and disposes the browser before destroying its host. Missing native support falls back to text/source and external-browser viewing.

## Saved artifacts

```text
results/tester_<timestamp>/
  input.csv                         Frozen dataset
  prompts.json                      Frozen prompt library
  templates/gemma_prompt.jinja       Frozen TranslateGemma template, when applicable
  translations/
    NN_<instruction>.csv            Retained per-ID translations and diagnostics
    *.state.json                    Request/input fingerprints and generation profile
    *.model_settings.json           Metadata and request-setting history
    *.request_attempts.jsonl         Request attempts and retry history
    translation_backups/            Previous CSV/state versions
  comet/scoring_<timestamp>/         COMET CSVs and summaries
  sacrebleu/                        Per-ID and corpus lexical scores
  logs/                             Process logs and report backups
  report.json                       Workflow checkpoint and per-ID statistics
  summary.csv                       Statistics per instruction/classification scope
  report.md                         Results, settings and column guide
  html_report_<unique-id>/           Portable HTML plus copied assets

results/automated_<timestamp>/
  automation.json                   Frozen resolved settings, jobs and progress
  experiment_config.json            Original experiment JSON
  prompts.json                      Session prompt-library snapshot
  inputs/                           Frozen datasets
  model_management/                 Native-only load receipts
  workflows/NNN/tester_<timestamp>/  Job workflows using the layout above
  comparison_<timestamp>/           Session comparison

results/comparison_<timestamp>/      Default standalone comparison
  report.html                       Review dashboard and detailed statistics
  comparison.json                   Comparison data and metadata
  summary.csv                       Model comparison statistics
  prompt_summary.csv                Prompt comparison statistics
  heatmaps.csv                      Shared-set matrix values and coverage
  segments.csv                      Per-ID scores, timing and errors
  assets/                           Copies of selected source artifacts
```

Discovery includes standalone workflows and nested automation jobs. Default comparison selects the latest workflow per model; explicit inputs retain all selected workflows. Portable exports resolve local artifacts within source roots and copy them for offline viewing.

## Data and comparison contracts

New datasets require `id,classification,category,source,reference`. IDs remain strings. Classification labels the source independently of topic/category and instruction variant. Historical unlabeled rows contribute only to Combined; labels are never inferred from predictions.

Translation/scoring artifacts are aligned against frozen input IDs and texts. Every expected ID appears in final statistics, including failed/missing outputs. Missing measurements stay null/blank; zero scores remain valid values. A successful response means completion, not correctness.

COMET scores usable translations once; Normal, Injection and Combined aggregate the corresponding segments. BLEU/chrF++ corpus scores are recalculated from raw subset texts. Combined scores are not averages of class means. Whole-process timing applies to Combined; per-class request timing uses that class's measurements.

`compare_models.py` validates input/prompt/template integrity and scoring compatibility. Model groups hold the dataset, prompt definition and generation/scoring settings constant. Prompt groups compare definitions within a model and request format/template. `src/comparison_heatmaps.py` builds compatible model-by-prompt cohorts and independent shared-ID sets for COMET, lexical metrics and request time. Entries without measurements remain visible but unranked; repeated runs are not pooled.

`src/report_dashboard.py` adapts single-workflow data and renders the shared browser interface. `src/comparison_report.py` adds comparison tables/diagnostics. `src/design_system.py` supplies shared desktop/report colors and display precision. Full-precision saved values remain available. Exports embed their data and scripts for offline viewing; regenerating an export creates a new snapshot.

## Source map and development

| Area | Main files |
| --- | --- |
| Orchestration | [run_benchmark.py](run_benchmark.py), [automated_benchmark.py](automated_benchmark.py) |
| Requests and model management | [translate.py](translate.py), [src/api_connection.py](src/api_connection.py), [model_manager.py](model_manager.py) |
| Specialized completions | [translate_gemma.py](translate_gemma.py), [translate_tildeopen.py](translate_tildeopen.py) |
| Prompt library | [prompts.json](prompts.json), [prompts.py](prompts.py), [src/prompt_catalog.py](src/prompt_catalog.py) |
| Checkpoints and request audit | [src/translation_resume.py](src/translation_resume.py), [src/model_settings.py](src/model_settings.py), [src/api_retries.py](src/api_retries.py) |
| Scoring | [score_workflow.py](score_workflow.py), [score_translations.py](score_translations.py), [score_sacrebleu.py](score_sacrebleu.py) |
| Statistics and reports | [src/benchmark_runtime.py](src/benchmark_runtime.py), [src/benchmark_reports.py](src/benchmark_reports.py), [export_html.py](export_html.py) |
| Comparisons and browser view | [compare_models.py](compare_models.py), [src/comparison_heatmaps.py](src/comparison_heatmaps.py), [src/comparison_report.py](src/comparison_report.py), [src/report_dashboard.py](src/report_dashboard.py) |
| Desktop | [gui.py](gui.py), [src/desktop_gui.py](src/desktop_gui.py), [src/gui_shell.py](src/gui_shell.py) |
| Data validation | [src/csv_io.py](src/csv_io.py), [src/classification.py](src/classification.py), [src/html_preservation.py](src/html_preservation.py) |

Run `.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v`. Tests use temporary artifacts, authenticated local mock servers, deterministic COMET substitutes and real SacreBLEU calculations. GUI tests isolate preference files; native HTML checks require Windows/WebView2.

When changing request construction or recovery, preserve validation of frozen inputs/prompts/templates and request identity. When changing scoring/reporting, check failed outputs, missing metadata, null measurements, zero scores, shared-ID calculations and portable artifact links. Keep this guide and the diagram aligned when moving pipeline stages.
