# English to Lithuanian translation

Compare the fluency and translation quality of four open models on the same English inputs. Run inference locally on an NVIDIA GPU and add COMET evaluation later.

## Current status

This repository contains ten test sentences, draft Lithuanian references, a dataset template, and configuration placeholders for four models. `test.py` runs translations through a local LM Studio server. The interfaces in `src/` remain skeletons, and COMET evaluation is not implemented yet.

Local hardware detected during setup: NVIDIA GeForce RTX 4060 Laptop GPU, approximately 8 GB VRAM; Python 3.12.7.

## Structure

```text
configs/models.yaml     Four model slots and suggested starting settings
test.py                 Working LM Studio translation runner
testTildeOpen.py         TildeOpen runner using the supplied reference prompt
data/sample.csv         Ten English sentences and draft Lithuanian references
data/template.csv       Header-only template for adding test examples
src/translate.py        Translation interface to implement after model selection
src/evaluate.py         Evaluation interface reserved for COMET
results/                Future model outputs and scores
requirements.txt        Starter configuration dependency
```

## Setup

From the project directory in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Select the four models before installing their inference dependencies. The appropriate CUDA-enabled PyTorch build, model library, tokenizer dependencies, and optional quantization packages depend on the chosen models. COMET dependencies will be added when evaluation is implemented.

## Test data

CSV files use UTF-8 and these columns:

- `id`: unique example identifier.
- `category`: the language feature or subject being tested.
- `source`: English input.
- `reference`: Lithuanian reference translation for later reference-based evaluation.

Copy `data/template.csv` to begin another dataset. Quote CSV fields containing commas. The ten examples in `data/sample.csv` are a smoke-test set, not enough to rank models reliably. References are generated drafts and should be reviewed by a fluent Lithuanian speaker before use as evaluation targets. Other fluent translations may also be correct.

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

## Planned output and evaluation

Translation results should contain `id`, `model`, `source`, `reference`, and `prediction`. Save run metadata alongside the results. Keep model predictions separate from reference translations.

COMET integration is deferred. Select a checkpoint and verify its required inputs, language coverage, and license before implementation. For a reference-based checkpoint, map `source`, `prediction`, and `reference` to the evaluator's expected fields. Do not invent scores or treat a COMET score alone as a full assessment of Lithuanian fluency.

## Run translations with LM Studio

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

The CSV includes `id`, `category`, `model`, `prompt_format`, `source`, `reference`, `prediction`, `finish_reason`, `elapsed_seconds`, and `error`. Rows are flushed as they complete, so completed results survive an interrupted run. Failed or truncated responses are marked in `error`, and the script exits with a nonzero status if any row fails. Inspect these rows before evaluation. Output uses UTF-8 with a BOM for Lithuanian text in Windows spreadsheet applications.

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
