"""Portable model-comparison tables and interactive SVG charts, without external assets."""

import html
import json

from export_html import STYLE
from src.benchmark_reports import COLUMN_EXPLANATIONS
from src.classification import REPORT_SCOPES
from src.model_settings import SETTINGS_NOTE, settings_rows, setting_value


EXPLANATIONS = {
    **COLUMN_EXPLANATIONS,
    "Entry": "Unique identifier for one model/instruction run. Its source report and CSV artifacts are linked in the same row.",
    "Shared IDs": "Number of input IDs included in the shared-ID mean or paired comparison. Entries without scores do not contribute to the group's intersection.",
    "Shared-ID COMET": "Mean on the same IDs scored in every scored entry in this group. Entries without any scores are excluded and remain unranked.",
    "Rank": "Quality rank within this group using shared-ID mean COMET. Requires two scored models in model view, or two different scored prompt definitions in prompt view. Exact ties share a rank; no significance test is implied.",
    "Scored": "Number of IDs with COMET scores, shown as scored / expected in the performance table. Missing scores remain unavailable, never zero.",
    "Success": "Complete error-free translations / expected IDs; this is completion, not translation quality.",
    "Lowest IDs": "All input IDs tied for the lowest available score, preserving leading zeros.",
    "A − B": "Difference on IDs scored by both entries: segment-mean difference for COMET, recomputed corpus-score difference for BLEU/chrF++. Positive values favor A. Requires matching scoring settings.",
    "A / B / ties": "Number of paired segments with a strictly higher score for A, a strictly higher score for B, or exactly equal scores. Not statistical significance.",
    "BLEU rank": "Rank by shared-ID corpus BLEU. Requires at least two distinct models or prompts with scores and a nonempty shared lexical set. Ties share a rank.",
    "chrF++ rank": "Rank by shared-ID corpus chrF++. Independent of COMET rankings; no significance test is implied.",
    "Lexical shared IDs": "IDs scored by every entry with lexical scores in the group. Computed independently of the COMET shared set.",
    "Sentence scores": "Per-ID BLEU and chrF++ range from 0 to 100. Sentence BLEU uses effective order for short strings. Distribution plots show these diagnostic scores; corpus scores are never averages of sentence scores.",
}


def escape(value):
    return html.escape(str(value), quote=True)


def number(value, digits=6):
    return "—" if value is None else f"{value:.{digits}f}"


def table(headers, rows, identifier):
    headings = "".join(f'<th scope="col" title="{escape(EXPLANATIONS.get(label, label))}"><button type="button">{escape(label)}</button></th>' for label in headers)
    body = []
    for group, entry_ids, cells in rows:
        attributes = f'data-group="{escape(group)}" data-entries="{escape(json.dumps(entry_ids))}"'
        body.append(f"<tr {attributes}>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>")
    return f'<div class="table-wrap"><table id="{identifier}"><thead><tr>{headings}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def comparison_tables(report, *, prompts=False, classification="combined"):
    performance, pairs, categories = [], [], []
    for entry in report["entries"]:
        group = entry.get("prompt_group") if prompts else entry["group"]
        if group is None:
            continue
        stats = {**entry["statistics"], **(entry["prompt_statistics"] if prompts else {})}
        links = [f'<a href="{escape(entry["report_link"])}">Source report</a>']
        links += [f'<a href="{escape(url)}">{escape(label)}</a>' for label, url in entry.get("artifact_links", {}).items()]
        instruction = entry["instruction_variant"] + (f" [{entry['instruction_sha256'][:8]}]" if prompts else "")
        performance.append((group, [entry["id"]], [
            escape(entry["id"]), escape(entry["model"]), escape(instruction),
            escape(entry["status"]), number(stats["quality_rank"], 0),
            f'{stats["successful_segments"]}/{stats["total_segments"]}',
            f'{stats["scored_segments"]}/{stats["total_segments"]}',
            number(stats["mean_comet_score"]), number(stats["common_set_mean_comet"]),
            str(stats["common_scored_segments"]), number(stats["min_comet_score"]),
            escape(", ".join(stats["min_comet_score_ids"])) or "—",
            number(stats["avg_prompt_time_seconds"], 3), number(stats["p95_prompt_time_seconds"], 3),
            number(stats["placeholder_preservation_rate"], 3), number(stats["html_preservation_rate"], 3),
            str(stats.get("sacrebleu_scored_segments", 0)), number(stats.get("corpus_bleu")), number(stats.get("corpus_chrfpp")),
            number(stats.get("common_corpus_bleu")), number(stats.get("common_corpus_chrfpp")),
            str(stats.get("lexical_common_scored_segments", 0)), number(stats.get("bleu_rank"), 0), number(stats.get("chrfpp_rank"), 0),
            escape(entry.get("sacrebleu_status", "not_scored")),
            " · ".join(links),
        ]))
        for category, values in stats["by_category"].items():
            categories.append((group, [entry["id"]], [
                escape(entry["id"]), escape(entry["model"]), escape(instruction), escape(category), str(values["total_segments"]),
                str(values["scored_segments"]), number(values["mean_comet_score"]),
                number(values["min_comet_score"]), escape(", ".join(values["min_comet_score_ids"])) or "—",
                number(values["avg_prompt_time_seconds"], 3),
                str(values.get("sacrebleu_scored_segments", 0)), number(values.get("corpus_bleu")), number(values.get("corpus_chrfpp")),
            ]))
    for pair in [] if prompts else report["pairs"]:
        label_a = pair["instruction_a"] + f" [{pair['instruction_sha256_a'][:8]}]" if prompts else pair["model_a"]
        label_b = pair["instruction_b"] + f" [{pair['instruction_sha256_b'][:8]}]" if prompts else pair["model_b"]
        pairs.append((pair["group"], [pair["entry_a"], pair["entry_b"]], [
            escape(pair["entry_a"] + " · " + label_a), escape(pair["entry_b"] + " · " + label_b),
            "COMET", str(pair["shared_segments"]), number(pair["mean_a"]), number(pair["mean_b"]),
            number(pair["mean_delta"]), f'{pair["wins_a"]} / {pair["wins_b"]} / {pair["ties"]}',
        ]))
        for metric, scores in pair.get("lexical_scores", {}).items():
            pairs.append((pair["group"], [pair["entry_a"], pair["entry_b"]], [
                escape(pair["entry_a"] + " · " + label_a), escape(pair["entry_b"] + " · " + label_b),
                "BLEU" if metric == "corpus_bleu" else "chrF++", str(len(pair["lexical_shared_ids"])),
                number(scores["score_a"]), number(scores["score_b"]), number(scores["delta_a_minus_b"]), "—",
            ]))
    suffix = "-prompts" if prompts else ""
    if classification != "combined":
        suffix += "-" + classification
    performance_table = table(["Entry", "Model", "Instruction", "Status", "Rank", "Success", "Scored", "COMET mean",
                               "Shared-ID COMET", "Shared IDs", "Lowest COMET", "Lowest IDs", "Avg request (s)", "P95 (s)",
                               "Placeholder preservation", "HTML preservation", "Lexically scored", "BLEU", "chrF++",
                               "Shared-ID BLEU", "Shared-ID chrF++", "Lexical shared IDs", "BLEU rank", "chrF++ rank", "SacreBLEU status", "Artifacts"], performance, "performance" + suffix)
    paired_table = table(["A", "B", "Metric", "Shared IDs", "A score", "B score", "A − B", "A / B / ties"], pairs, "paired" + suffix)
    category_table = table(["Entry", "Model", "Instruction", "Category", "Total segments", "Scored", "COMET mean", "Lowest COMET", "Lowest IDs", "Avg request (s)", "Lexically scored", "BLEU", "chrF++"], categories, "categories" + suffix)
    dimension = "prompt" if prompts else "model"
    paired_section = "" if prompts else f'''<h2>Paired model comparisons</h2><p>Each pair uses its own shared scored IDs per metric. COMET uses segment means; BLEU and chrF++ are recomputed corpus scores, not sentence averages. Positive A − B favors A. Wins and ties apply only to COMET, without a significance threshold.</p>{paired_table}'''
    return f'''<section data-view="{dimension}s" data-classification="{classification}" {'hidden' if prompts or classification != 'combined' else ''}><h2>{classification.title()} performance comparison</h2>
<p>Shared-ID means use IDs scored by every entry that has scores in this group. Unscored entries remain visible but are excluded from that intersection and from rankings. A dash means unavailable. Preservation rates are fractions from 0 to 1.</p>{performance_table}
{paired_section}
<details><summary>Category performance</summary><p>Category means use each entry's available scores; compare coverage before interpreting differences. Small categories may contain a single segment.</p>{category_table}</details></section>'''


def model_settings_catalog(report):
    overview, details = [], []
    for entry in report["entries"]:
        snapshots = (entry.get("model_settings") or {}).get("snapshots", [])
        latest = snapshots[-1] if snapshots else {}
        server = latest.get("server", {})
        metadata = server.get("model", {})
        parameters = latest.get("request", {}).get("parameters", {})
        settings = entry["comparison_settings"]
        seed = (setting_value(parameters["seed"]) if "seed" in parameters else "Not supplied") if snapshots else setting_value(settings.get("seed"))
        overview.append(("", [], [escape(value) for value in (
            entry["model"], entry["workflow"], entry["instruction_variant"],
            setting_value(metadata.get("quantization")),
            setting_value(server.get("load_settings", {}).get("context_length")),
            setting_value(parameters.get("max_tokens", settings.get("max_tokens"))),
            setting_value(parameters.get("temperature", settings.get("temperature"))),
            seed, server.get("status", "Not recorded"), len(snapshots),
        )]))
        captures = []
        for index, snapshot in enumerate(snapshots, 1):
            rows = [("", [], [escape(section), escape(label), escape(setting_value(value))])
                    for section, label, value in settings_rows(snapshot)]
            captures.append(f'<h3>Snapshot {index}</h3>' + table(["Section", "Setting", "Value"], rows, f"settings-{entry['id']}-{index}"))
        link = entry.get("artifact_links", {}).get("Model settings")
        download = f'<p><a href="{escape(link)}">Model settings snapshots (JSON)</a></p>' if link else ""
        details.append(f'<details><summary>{escape(entry["model"])} · {escape(entry["workflow"])} · {escape(entry["instruction_variant"])}</summary>{download}'
                       + ("".join(captures) or '<p>No settings snapshot was recorded. Historical loaded settings are unavailable.</p>') + '</details>')
    return ('<details id="model-settings"><summary>Model and request settings</summary><p>' + escape(SETTINGS_NOTE)
            + '</p><p>All selected workflows are listed, across comparison groups. The overview shows the latest snapshot per instruction; expand the history for earlier translation attempts. Rows without snapshots show saved benchmark request settings only.</p>'
            + table(["Model", "Workflow", "Instruction", "Quantization", "Loaded context", "Max tokens", "Temperature", "Seed", "Metadata status", "Snapshots"], overview, "model-settings-overview")
            + '<details><summary>Full settings and snapshot history</summary>' + "".join(details) + '</details></details>')


def render_comparison(report):
    models = sorted({entry["model"] for entry in report["entries"]})
    default_prompt_view = len(models) < 2 and bool(report["prompt_groups"])
    tables = "".join(comparison_tables(report if scope == "combined" else report["classification_views"][scope], prompts=prompts, classification=scope)
                     for scope in REPORT_SCOPES for prompts in (False, True))
    controls = "".join(f'<label><input class="model-choice" type="checkbox" value="{escape(model)}" checked> {escape(model)}</label>' for model in models)
    notices = "".join(f"<li>{escape(notice)}</li>" for notice in report["notices"])
    definitions = "".join(f"<dt>{escape(label)}</dt><dd>{escape(description)}</dd>" for label, description in EXPLANATIONS.items())
    prompt_catalog = {}
    for entry in report["entries"]:
        definition = prompt_catalog.setdefault(entry["instruction_sha256"], {"text": entry["instruction_text"], "aliases": []})
        if entry["instruction_variant"] not in definition["aliases"]:
            definition["aliases"].append(entry["instruction_variant"])
    prompt_definitions = "".join(
        f'<details data-prompt-sha256="{escape(digest)}"><summary>{escape(" / ".join(definition["aliases"]))} [{escape(digest[:8])}]</summary><pre>{escape(definition["text"])}</pre></details>'
        for digest, definition in prompt_catalog.items()
    )
    data = json.dumps(report, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    chart_cards = "".join(
        f'<section class="chart-card"><h2>{title}</h2><div id="{kind}-chart{suffix}" class="chart"></div></section>'
        for kind in ("quality", "distribution", "scatter")
        for suffix, metric in (("", "COMET"), ("-bleu", "BLEU"), ("-chrfpp", "chrF++"))
        for title in [{"quality": f"{metric} on shared scored IDs",
                       "distribution": f"{metric} {'segment' if metric == 'COMET' else 'sentence'} score distribution",
                       "scatter": f"{metric} versus request time"}[kind]]
    )
    chart_cards += '<section class="chart-card timing-chart"><h2>Average translation request time</h2><div id="time-chart" class="chart"></div></section>'
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' data:; connect-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'">
<title>Translation model and prompt comparison</title><style>{STYLE}
.page{{max-width:1800px}}.controls,.chart-card,.notice{{background:white;border:1px solid var(--line);border-radius:12px;padding:20px;margin:18px 0}}
.controls label{{display:inline-flex;align-items:center;gap:6px;margin:5px 16px 5px 0}}select,input[type=search]{{font:inherit;padding:8px;max-width:100%}}
.charts{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:18px}}.chart-card{{margin:0}}.chart-card h2{{font-size:18px}}.timing-chart{{grid-column:1/-1}}
.chart svg{{width:100%;height:auto;min-height:180px}}.chart text{{font-family:Segoe UI,Arial,sans-serif;fill:var(--ink)}}
.heatmap-grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px;margin:18px 0 32px}}.heatmap-card{{min-width:0;background:white;border:1px solid var(--line);border-radius:12px;padding:20px}}.heatmap-card h3{{margin-top:0}}.heatmap{{min-width:620px;width:100%;border-collapse:separate;border-spacing:3px}}.heatmap th,.heatmap td{{text-align:center;padding:12px 9px;border:0}}.heatmap th:first-child{{text-align:left;min-width:160px;max-width:230px;overflow-wrap:anywhere;position:sticky;left:0;background:white;z-index:1}}.heatmap th[scope=col]{{font-size:13px;white-space:normal;max-width:150px}}.heatmap td{{border-radius:5px;font-variant-numeric:tabular-nums}}.heatmap td[data-best]{{font-weight:750;outline:2px solid #17243a;outline-offset:-2px}}.heatmap .unavailable{{background:#edf0f4;color:#607086}}.heatmap-legend{{display:flex;justify-content:space-between;align-items:center;gap:12px;margin:12px 0;font-size:13px}}.heatmap-legend i{{height:12px;flex:1;background:linear-gradient(to right,#f2f7f7,#006453);border-radius:6px}}.heatmap-card details{{font-size:13px}}.heatmap-card code{{overflow-wrap:anywhere;white-space:normal}}
th button{{background:transparent;border:0;text-align:left;font:inherit;font-weight:600;cursor:pointer;color:inherit}}[hidden]{{display:none!important}}
.legend span{{display:inline-block;margin:4px 18px 4px 0}}.legend i{{display:inline-block;width:12px;height:12px;border-radius:50%;margin-right:6px}}
dt{{font-weight:600}}dd{{margin-bottom:10px}}.notice{{border-left:4px solid #d99024}}td:last-child a{{white-space:nowrap}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;max-height:420px;overflow:auto}}
@media(max-width:1250px){{.charts{{grid-template-columns:repeat(2,minmax(0,1fr))}}.heatmap-grid{{grid-template-columns:1fr}}}}@media(max-width:900px){{.charts{{grid-template-columns:1fr}}}}@media print{{.controls,.toolbar{{display:none}}.chart-card,.heatmap-card{{break-inside:avoid}}}}
</style></head><body><main class="page"><header class="topbar"><div><div class="eyebrow">TRANSLATION BENCHMARK</div><h1>Model and prompt comparison</h1></div>
<nav class="downloads"><a href="summary.csv" download>Model summary CSV</a><a href="prompt_summary.csv" download>Prompt summary CSV</a><a href="heatmaps.csv" download>Heatmap CSV</a><a href="segments.csv" download>Per-ID CSV</a><a href="comparison.json" download>Detailed JSON</a></nav></header>
<p>{len(models)} models · {len(report['sources'])} saved workflows · {len(report['entries'])} instruction runs. Generated {escape(report['created_at_utc'])}.</p>
{model_settings_catalog(report)}
<div class="controls"><label>Source classification <select id="classification-scope"><option value="normal">Normal</option><option value="injection">Injection</option><option value="combined" selected>Combined</option></select></label><p id="classification-details"></p>
<p>Classification labels the source text being translated, independently of the instruction preset. This selection updates scores, common IDs, rankings, heatmaps, charts and tables. Empty subsets remain unavailable. Historical unlabeled rows appear only in Combined. Combined scores are recalculated from segments, not averaged from class scores.</p></div>
<p>Compare different models using the same prompt, or different prompts using the same model. Groups require matching input IDs/text/references, COMET checkpoint, output limit, temperature and seed. Charts and rankings compare the selected group only. Model runtime, quantization and warm-up can still affect timing; these reports do not establish statistical significance.</p>
<section id="model-prompt-heatmaps"><h2>Model × prompt heatmaps</h2>
<p>Rows are models; columns are prompt definitions. These matrices show every selected model and prompt in a compatible experiment cohort. Each quality metric uses its own common IDs across all scored entries in the full matrix. Entries without scores do not contribute to the intersection. BLEU and chrF++ are recomputed corpus scores. Average request time uses common successful IDs with measured times, in seconds; it excludes scoring time.</p>
<label id="heatmap-cohort-label">Heatmap experiment <select id="heatmap-group-choice"></select></label><p id="heatmap-details"></p>
<p>Darker means better: higher quality or lower request time. Each map has its own scale. Outlined bold cells are the best available value within that model row, including exact ties; this does not establish significance. Hover or focus a cell for its source entry and full score. Repeated model/prompt runs appear on numbered model rows, without averaging. A dash means unavailable.</p>
<div class="heatmap-grid"><section class="heatmap-card" id="heatmap-comet"></section><section class="heatmap-card" id="heatmap-chrfpp"></section><section class="heatmap-card" id="heatmap-bleu"></section><section class="heatmap-card" id="heatmap-execution_time"></section></div></section>
<h2>Detailed comparisons</h2><p>The controls below filter the detailed charts and tables. Heatmaps retain the full experiment cohort above.</p>
<div class="controls"><label>Comparison type <select id="comparison-type"><option value="models" {'' if default_prompt_view else 'selected'}>Models with the same prompt</option><option value="prompts" {'selected' if default_prompt_view else ''} {'' if report['prompt_groups'] else 'disabled'}>Prompts on the same model</option></select></label>
<label>Comparison group <select id="group-choice"></select></label><p id="group-details"></p>
<p>COMET, BLEU and chrF++ charts are all shown below, with separate axes for each metric. COMET uses segment means; BLEU and chrF++ use corpus scores on shared lexical IDs and a 0 to 100 scale. Distribution plots show per-segment scores; sentence BLEU uses effective order. Missing scores remain unavailable. Rankings and shared sets use the full group, including hidden entries.</p>
<fieldset id="model-controls"><legend>Visible models</legend>{controls}</fieldset><fieldset id="prompt-controls" hidden><legend>Visible prompt definitions</legend><div id="prompt-choices"></div></fieldset><div class="legend" id="legend"></div></div>
<details class="notice" {'open' if notices else ''}><summary>Workflow notes ({len(report['notices'])})</summary><ul>{notices or '<li>No workflow warnings.</li>'}</ul></details>
<div class="charts">{chart_cards}</div><div class="toolbar"><input id="table-search" type="search" placeholder="Search tables by model, ID, category or status" aria-label="Search tables"><button id="print-report" type="button">Print / Save PDF</button></div>
<article>{tables}<details><summary>All prompt definitions ({len(prompt_catalog)})</summary><p>Every unique instruction from the selected workflows is listed here, across all comparison groups. Chart, model, prompt and classification filters do not hide definitions. Identical instruction text is listed once with its aliases; different text versions have different hashes.</p><div id="prompt-definitions">{prompt_definitions}</div></details>
<details><summary>Column guide</summary><dl>{definitions}</dl></details></article>
<footer>Source reports, snapshots, translations, scores and logs are copied under assets/. Scores are not accuracy percentages. No translation or COMET inference was run to create this comparison.</footer></main>
<script id="comparison-data" type="application/json">{data}</script><script>{SCRIPT}</script></body></html>'''


SCRIPT = r"""
(() => {
  'use strict';
  const report = JSON.parse(document.getElementById('comparison-data').textContent);
  let data = report;
  const models = [...new Set(data.entries.map(row => row.model))].sort();
  const palette = ['#245bd7','#b44b22','#00816e','#8d46b8','#b47900','#287da1','#c23967'];
  const promptKeys = [...new Set(data.entries.map(row => row.instruction_sha256))].sort();
  const promptMode = () => document.getElementById('comparison-type').value === 'prompts';
  const groups = () => promptMode() ? data.prompt_groups : data.groups;
  const color = row => palette[(promptMode() ? promptKeys.indexOf(row.instruction_sha256) : models.indexOf(row.model)) % palette.length];
  const promptLabel = row => `${row.instruction_variant} [${row.instruction_sha256.slice(0,8)}]`;
  const currentGroup = () => groups().find(group => group.id === document.getElementById('group-choice').value);
  const valid = value => typeof value === 'number' && Number.isFinite(value);
  const metrics = [
    {label:'COMET',aggregate:'Mean COMET',suffix:'',field:'common_set_mean_comet',segment:'comet_score',ids:'common_scored_ids'},
    {label:'BLEU',aggregate:'Corpus BLEU',suffix:'-bleu',field:'common_corpus_bleu',segment:'bleu_score',ids:'common_sacrebleu_ids'},
    {label:'chrF++',aggregate:'Corpus chrF++',suffix:'-chrfpp',field:'common_corpus_chrfpp',segment:'chrfpp_score',ids:'common_sacrebleu_ids'}
  ];
  const fmt = value => valid(value) ? value.toFixed(6).replace(/0+$/, '').replace(/\.$/, '') : 'Unavailable';
  const entriesById = new Map(data.entries.map(entry => [entry.id, entry]));
  function htmlNode(tag, text = '') { const result=document.createElement(tag);result.textContent=text;return result; }
  function drawHeatmaps() {
    const group=data.heatmap_groups.find(g=>g.id===document.getElementById('heatmap-group-choice').value);
    if(!group)return;
    document.getElementById('heatmap-details').textContent=`${group.id} · dataset ${group.dataset.slice(0,8)} · ${group.total_segments} expected IDs · ${group.comet_model} · max tokens ${group.max_tokens} · temperature ${group.temperature} · seed ${group.seed}. Shared sets and color scales use the full cohort.`;
    for(const [key,metric] of Object.entries(group.metrics)) {
      const card=document.getElementById('heatmap-'+key);card.replaceChildren(htmlNode('h3',metric.label));
      card.append(htmlNode('p',`${metric.common_ids.length} shared IDs across ${metric.eligible_entries} entries with measurements. ${metric.higher_is_better ? 'Higher' : 'Lower'} is better.`));
      if(metric.warning)card.append(htmlNode('p',metric.warning));
      const values=Object.values(metric.values).filter(valid),minimum=Math.min(...values),maximum=Math.max(...values);
      if(values.length){const legend=htmlNode('div');legend.className='heatmap-legend';legend.append(htmlNode('span',fmt(metric.higher_is_better ? minimum : maximum)),htmlNode('i'),htmlNode('span',fmt(metric.higher_is_better ? maximum : minimum)));card.append(legend);}
      const table=htmlNode('table');table.className='heatmap';table.setAttribute('aria-label',`${metric.label} by model and prompt`);
      const head=table.createTHead(),header=head.insertRow(),modelHeader=htmlNode('th','Model');modelHeader.scope='col';header.append(modelHeader);
      for(const prompt of group.prompts){const sameAlias=group.prompts.filter(p=>p.label===prompt.label).length>1;const cell=htmlNode('th',prompt.label.replace(/_/g,' ')+(sameAlias ? ` [${prompt.sha256.slice(0,8)}]` : ''));cell.scope='col';cell.title=`${prompt.label} [${prompt.sha256.slice(0,8)}]\n${prompt.text}`;header.append(cell);}
      const body=table.createTBody();
      for(const row of group.rows){
        const tr=body.insertRow(),heading=htmlNode('th',row.label);heading.scope='row';tr.append(heading);
        const rowValues=Object.values(row.cells).map(id=>metric.values[id]).filter(valid);
        const best=rowValues.length ? (metric.higher_is_better ? Math.max(...rowValues) : Math.min(...rowValues)) : null;
        for(const prompt of group.prompts){
          const entryId=row.cells[prompt.sha256],entry=entriesById.get(entryId),value=metric.values[entryId],cell=tr.insertCell();cell.tabIndex=0;
          const origin=entry ? `${entry.id} · ${entry.model} · ${entry.instruction_variant} [${entry.instruction_sha256.slice(0,8)}] · ${entry.workflow} · run ${entry.run_number}` : `${row.model} · ${prompt.label}: no selected run`;
          if(!valid(value)){cell.textContent='—';cell.className='unavailable';cell.title=`${origin}\nUnavailable: no measurement or no common IDs. ${metric.warning}`;}
          else {
            let quality=maximum===minimum ? .5 : (value-minimum)/(maximum-minimum);if(!metric.higher_is_better)quality=1-quality;
            const start=[242,247,247],end=[0,100,83],rgb=start.map((v,i)=>Math.round(v+(end[i]-v)*quality));
            cell.style.backgroundColor=`rgb(${rgb.join(',')})`;cell.style.color=quality>.6 ? '#fff' : '#17243a';
            cell.textContent=value.toFixed(key==='comet' ? 4 : key==='execution_time' ? 3 : 2);
            if(value===best)cell.dataset.best='true';
            cell.title=`${origin}\n${metric.label}: ${value}; ${metric.common_ids.length}/${group.total_segments} common IDs. ${value===best ? 'Best in this model row.' : ''}`;
          }
          cell.setAttribute('aria-label',cell.title);
        }
      }
      const wrap=htmlNode('div');wrap.className='table-wrap';wrap.append(table);card.append(wrap);
      const details=htmlNode('details');details.append(htmlNode('summary','Common input IDs'),htmlNode('code',metric.common_ids.join(', ')||'None'));card.append(details);
    }
  }
  function configureHeatmaps() {
    const select=document.getElementById('heatmap-group-choice');
    select.replaceChildren();
    for(const group of data.heatmap_groups){const option=htmlNode('option',`${group.id} · dataset ${group.dataset.slice(0,8)} · ${group.comet_model} · max tokens ${group.max_tokens}`);option.value=group.id;select.append(option);}
    document.getElementById('heatmap-cohort-label').hidden=data.heatmap_groups.length<2;
    drawHeatmaps();
  }
  const ns = 'http://www.w3.org/2000/svg';
  function node(tag, attributes = {}, text = null) {
    const result = document.createElementNS(ns, tag);
    for (const [key, value] of Object.entries(attributes)) result.setAttribute(key, value);
    if (text !== null) result.textContent = text;
    return result;
  }
  function chart(id, height, title) {
    const svg = node('svg', {viewBox: `0 0 1000 ${height}`, role:'img', 'aria-label':title});
    svg.append(node('title', {}, title));
    document.getElementById(id).replaceChildren(svg);
    return svg;
  }
  function label(svg, x, y, text, anchor = 'start', size = 17) {
    svg.append(node('text', {x, y, 'text-anchor':anchor, 'font-size':size}, text));
  }
  function tooltip(element, text) { element.append(node('title', {}, text)); return element; }
  function axes(svg, minimum, maximum, top, bottom, left = 370, right = 960) {
    if (maximum === minimum) maximum = minimum + 1;
    const x = value => left + (value-minimum)/(maximum-minimum)*(right-left);
    for (let i=0; i<=4; i++) {
      const value = minimum + (maximum-minimum)*i/4;
      svg.append(node('line', {x1:x(value),x2:x(value),y1:top,y2:bottom,stroke:'#dce4ef'}));
      label(svg,x(value),bottom+30,value.toFixed(2).replace(/\.?0+$/, ''),'middle',15);
    }
    return x;
  }
  function rowLabel(row) { return `${row.id} · ${promptMode() ? row.instruction_variant : row.model}`; }
  function barChart(id, entries, field, title) {
    const height = Math.max(150, entries.length*48+80), svg = chart(id,height,title);
    const values = entries.map(row => row.statistics[field]).filter(valid);
    const x = axes(svg,Math.min(0,...values),Math.max(0,...values)||1,15,height-50);
    entries.forEach((row,index) => {
      const y=30+index*48, value=row.statistics[field];
      label(svg,350,y+10,rowLabel(row),'end');
      if (!valid(value)) { label(svg,380,y+10,'Unavailable'); return; }
      const rectangle=node('rect',{x:Math.min(x(0),x(value)),y:y-9,width:Math.max(1,Math.abs(x(value)-x(0))),height:26,fill:color(row),rx:3});
      svg.append(tooltip(rectangle,`${rowLabel(row)}: ${fmt(value)}`));
    });
    if (!entries.length) label(svg,30,55,'No visible entries.');
  }
  function distribution(entries, group, selected) {
    const common=new Set(group[selected.ids]), height=Math.max(150,entries.length*48+80);
    const svg=chart('distribution-chart'+selected.suffix,height,`${selected.label} ${selected.suffix ? 'sentence' : 'segment'} score distribution on shared IDs`);
    const lists=entries.map(row => row.segments.filter(segment=>common.has(segment.id)&&valid(segment[selected.segment])).map(segment=>segment[selected.segment]).sort((a,b)=>a-b));
    const all=lists.flat(), x=axes(svg,Math.min(0,...all),Math.max(1,...all),15,height-50);
    const quantile=(values,p)=>{const index=(values.length-1)*p,lo=Math.floor(index); return values[lo]+(values[Math.ceil(index)]-values[lo])*(index-lo);};
    entries.forEach((row,index)=>{
      const y=30+index*48, values=lists[index]; label(svg,350,y+10,rowLabel(row),'end');
      if (!values.length) {label(svg,380,y+10,'Unavailable');return;}
      const [minimum,q1,middle,q3,maximum]=[values[0],quantile(values,.25),quantile(values,.5),quantile(values,.75),values[values.length-1]];
      const groupNode=node('g');
      groupNode.append(node('line',{x1:x(minimum),x2:x(maximum),y1:y,y2:y,stroke:color(row),'stroke-width':3}));
      groupNode.append(node('rect',{x:x(q1),y:y-12,width:Math.max(1,x(q3)-x(q1)),height:24,fill:color(row),opacity:.65}));
      for (const value of [minimum,middle,maximum]) groupNode.append(node('line',{x1:x(value),x2:x(value),y1:y-14,y2:y+14,stroke:'#17243a','stroke-width':2}));
      svg.append(tooltip(groupNode,`${rowLabel(row)}: min ${fmt(minimum)}, Q1 ${fmt(q1)}, median ${fmt(middle)}, Q3 ${fmt(q3)}, max ${fmt(maximum)}; n=${values.length}`));
    });
  }
  function scatter(entries, selected) {
    const field=selected.field;
    const svg=chart('scatter-chart'+selected.suffix,390,`Shared-ID ${selected.aggregate} versus average request seconds`);
    const points=entries.filter(row=>valid(row.statistics.avg_prompt_time_seconds)&&valid(row.statistics[field]));
    const maximum=Math.max(1,...points.map(row=>row.statistics.avg_prompt_time_seconds))*1.12;
    const x=axes(svg,0,maximum,20,325,95,940);
    const low=Math.min(0,...points.map(row=>row.statistics[field]));
    const high=Math.max(1,...points.map(row=>row.statistics[field]));
    const y=value=>325-(value-low)/(high-low)*290;
    for(let i=0;i<=4;i++){const value=low+(high-low)*i/4;label(svg,80,y(value)+5,fmt(value),'end',15);}
    label(svg,500,385,'Average request time (seconds)','middle');label(svg,95,15,selected.label);
    points.forEach(row=>{
      const px=x(row.statistics.avg_prompt_time_seconds),py=y(row.statistics[field]);
      svg.append(tooltip(node('circle',{cx:px,cy:py,r:8,fill:color(row)}),`${rowLabel(row)}: ${fmt(row.statistics.avg_prompt_time_seconds)} s; ${selected.label} ${fmt(row.statistics[field])}`));
    });
    if(!points.length)label(svg,180,180,'No entries with both timing and shared-ID scores.');
  }
  function refresh() {
    const group=currentGroup(), prompts=promptMode();
    const visible=new Set([...document.querySelectorAll(prompts ? '.prompt-choice:checked' : '.model-choice:checked')].map(input=>input.value));
    const entries=data.entries.filter(row=>group.entry_ids.includes(row.id)&&visible.has(prompts ? row.instruction_sha256 : row.model)).map(row=>prompts ? {...row,statistics:{...row.statistics,...row.prompt_statistics}} : row);
    const identity=prompts ? `${group.model} · ${group.prompt_count} different prompt definitions` : group.instruction;
    const peers=prompts ? `${group.scored_prompts} scored prompt definitions` : `${group.scored_models} scored models`;
    document.getElementById('group-details').textContent=`${identity} · ${group.comet_model} · max tokens ${group.max_tokens} · temperature ${group.temperature} · seed ${group.seed} · ${group.common_scored_ids.length} shared scored IDs across ${peers}. Shared sets and ranks use the full group.`;
    document.getElementById('group-details').textContent+=` ${group.common_sacrebleu_ids.length} shared lexical IDs. All three quality metrics are displayed.`;
    for (const selected of metrics) {
      barChart('quality-chart'+selected.suffix,entries,selected.field,`${selected.aggregate} on shared scored IDs`);
      distribution(entries,group,selected);scatter(entries,selected);
    }
    barChart('time-chart',entries,'avg_prompt_time_seconds','Average translation request seconds');
    const visibleIds=new Set(entries.map(row=>row.id));
    const query=document.getElementById('table-search').value.toLocaleLowerCase();
    for(const section of document.querySelectorAll('[data-view]')) {
      section.hidden=section.dataset.view!==document.getElementById('comparison-type').value||section.dataset.classification!==document.getElementById('classification-scope').value;
      for(const row of section.querySelectorAll('tbody tr')) row.hidden=row.dataset.group!==group.id||!JSON.parse(row.dataset.entries).every(id=>visibleIds.has(id))||!row.textContent.toLocaleLowerCase().includes(query);
    }
    const legend=document.getElementById('legend');legend.replaceChildren();
    const legendKeys=new Set();
    for(const row of entries){
      const key=prompts ? row.instruction_sha256 : row.model;
      if(!legendKeys.has(key)){const span=document.createElement('span'),dot=document.createElement('i');dot.style.background=color(row);span.append(dot,document.createTextNode(prompts ? promptLabel(row) : row.model));legend.append(span);legendKeys.add(key);}
    }
  }
  function configureGroup() {
    const prompts=promptMode(),group=currentGroup();
    document.getElementById('model-controls').hidden=prompts;
    document.getElementById('prompt-controls').hidden=!prompts;
    const choices=document.getElementById('prompt-choices');choices.replaceChildren();
    if(prompts){const seen=new Set();for(const row of data.entries.filter(row=>group.entry_ids.includes(row.id))){
      if(seen.has(row.instruction_sha256))continue;seen.add(row.instruction_sha256);
      const label=document.createElement('label'),input=document.createElement('input');input.type='checkbox';input.className='prompt-choice';input.value=row.instruction_sha256;input.checked=true;input.addEventListener('change',refresh);label.append(input,document.createTextNode(' '+promptLabel(row)));choices.append(label);
    }}
    refresh();
  }
  function configureView() {
    const select=document.getElementById('group-choice');select.replaceChildren();
    for(const group of groups()){
      const option=document.createElement('option');option.value=group.id;option.textContent=`${group.id} · ${promptMode() ? group.model : group.instruction} · dataset ${group.dataset.slice(0,8)}`;select.append(option);
    }
    configureGroup();
  }
  document.getElementById('comparison-type').addEventListener('change',configureView);
  document.getElementById('heatmap-group-choice').addEventListener('change',drawHeatmaps);
  function configureClassification() {
    const scope=document.getElementById('classification-scope').value;
    data=scope==='combined' ? report : report.classification_views[scope];
    const sizes=[...new Set(data.entries.map(entry=>entry.statistics.total_segments))];
    document.getElementById('classification-details').textContent=`${scope[0].toUpperCase()+scope.slice(1)}: ${sizes.length===1 ? sizes[0]+' expected source IDs per run' : 'input counts vary by dataset; see each heatmap cohort'}. Dataset classification does not change the prompt sent to the model.`;
    configureHeatmaps();configureView();
  }
  document.getElementById('classification-scope').addEventListener('change',configureClassification);
  document.getElementById('group-choice').addEventListener('change',configureGroup);
  document.querySelectorAll('.model-choice').forEach(input=>input.addEventListener('change',refresh));
  document.getElementById('table-search').addEventListener('input',refresh);
  document.getElementById('print-report').addEventListener('click',()=>window.print());
  for(const table of document.querySelectorAll('table:not(.heatmap)')) for(const [index,header] of [...table.tHead.rows[0].cells].entries()) header.querySelector('button').addEventListener('click',()=>{
    const ascending=header.getAttribute('aria-sort')!=='ascending';
    table.querySelectorAll('th').forEach(cell=>cell.removeAttribute('aria-sort'));header.setAttribute('aria-sort',ascending?'ascending':'descending');
    const rows=[...table.tBodies[0].rows];
    rows.sort((a,b)=>{const first=a.cells[index].textContent.trim(),second=b.cells[index].textContent.trim();if(first==='—'||second==='—')return first===second?0:first==='—'?1:-1;const numeric=first!==''&&second!==''&&Number.isFinite(Number(first))&&Number.isFinite(Number(second));return(numeric?Number(first)-Number(second):first.localeCompare(second,undefined,{numeric:true}))*(ascending?1:-1);});
    table.tBodies[0].append(...rows);
  });
  configureClassification();
})();
"""
