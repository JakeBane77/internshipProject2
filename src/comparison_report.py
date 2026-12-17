"""Portable model-comparison tables and interactive SVG charts, without external assets."""

import html
import json

from export_html import STYLE
from src.benchmark_reports import COLUMN_EXPLANATIONS


EXPLANATIONS = {
    **COLUMN_EXPLANATIONS,
    "Entry": "Unique identifier for one model/instruction run. Its source report and CSV artifacts are linked in the same row.",
    "Shared IDs": "Number of input IDs included in the shared-ID mean or paired comparison. Entries without scores do not contribute to the group's intersection.",
    "Shared-ID COMET": "Mean on the same IDs scored in every scored entry in this group. Entries without any scores are excluded and remain unranked.",
    "Rank": "Quality rank within this group, using shared-ID mean COMET. Requires at least two scored models. Exact ties share a rank; no significance test is implied.",
    "Scored": "Number of IDs with COMET scores, shown as scored / expected in the performance table. Missing scores remain unavailable, never zero.",
    "Success": "Complete error-free translations / expected IDs; this is completion, not translation quality.",
    "Lowest IDs": "All input IDs tied for the lowest available score, preserving leading zeros.",
    "A − B": "Mean paired COMET difference on IDs scored by both entries. Positive values favor A. Different checkpoints cannot be compared directly.",
    "A / B / ties": "Number of paired segments with a strictly higher score for A, a strictly higher score for B, or exactly equal scores. Not statistical significance.",
}


def escape(value):
    return html.escape(str(value), quote=True)


def number(value, digits=6):
    return "—" if value is None else f"{value:.{digits}f}"


def table(headers, rows, identifier):
    headings = "".join(f'<th scope="col" title="{escape(EXPLANATIONS.get(label, label))}"><button type="button">{escape(label)}</button></th>' for label in headers)
    body = []
    for group, models, cells in rows:
        attributes = f'data-group="{escape(group)}" data-models="{escape(json.dumps(models))}"'
        body.append(f"<tr {attributes}>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>")
    return f'<div class="table-wrap"><table id="{identifier}"><thead><tr>{headings}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def render_comparison(report):
    models = sorted({entry["model"] for entry in report["entries"]})
    performance, pairs, categories = [], [], []
    for entry in report["entries"]:
        stats = entry["statistics"]
        links = [f'<a href="{escape(entry["report_link"])}">Source report</a>']
        links += [f'<a href="{escape(url)}">{escape(label)}</a>' for label, url in entry.get("artifact_links", {}).items()]
        performance.append((entry["group"], [entry["model"]], [
            escape(entry["id"]), escape(entry["model"]), escape(entry["instruction_variant"]),
            escape(entry["status"]), number(stats["quality_rank"], 0),
            f'{stats["successful_segments"]}/{stats["total_segments"]}',
            f'{stats["scored_segments"]}/{stats["total_segments"]}',
            number(stats["mean_comet_score"]), number(stats["common_set_mean_comet"]),
            str(stats["common_scored_segments"]), number(stats["min_comet_score"]),
            escape(", ".join(stats["min_comet_score_ids"])) or "—",
            number(stats["avg_prompt_time_seconds"], 3), number(stats["p95_prompt_time_seconds"], 3),
            number(stats["placeholder_preservation_rate"], 3), number(stats["html_preservation_rate"], 3),
            " · ".join(links),
        ]))
        for category, values in stats["by_category"].items():
            categories.append((entry["group"], [entry["model"]], [
                escape(entry["id"]), escape(entry["model"]), escape(category), str(values["total_segments"]),
                str(values["scored_segments"]), number(values["mean_comet_score"]),
                number(values["min_comet_score"]), escape(", ".join(values["min_comet_score_ids"])) or "—",
                number(values["avg_prompt_time_seconds"], 3),
            ]))
    for pair in report["pairs"]:
        pairs.append((pair["group"], [pair["model_a"], pair["model_b"]], [
            escape(pair["entry_a"] + " · " + pair["model_a"]), escape(pair["entry_b"] + " · " + pair["model_b"]),
            str(pair["shared_segments"]), number(pair["mean_a"]), number(pair["mean_b"]),
            number(pair["mean_delta"]), f'{pair["wins_a"]} / {pair["wins_b"]} / {pair["ties"]}',
        ]))
    performance_table = table(["Entry", "Model", "Instruction", "Status", "Rank", "Success", "Scored", "COMET mean",
                               "Shared-ID COMET", "Shared IDs", "Lowest COMET", "Lowest IDs", "Avg request (s)", "P95 (s)",
                               "Placeholder preservation", "HTML preservation", "Artifacts"], performance, "performance")
    paired_table = table(["A", "B", "Shared IDs", "A mean", "B mean", "A − B", "A / B / ties"], pairs, "paired")
    category_table = table(["Entry", "Model", "Category", "Total segments", "Scored", "COMET mean", "Lowest COMET", "Lowest IDs", "Avg request (s)"], categories, "categories")
    options = "".join(f'<option value="{escape(group["id"])}">{escape(group["id"] + " · " + group["instruction"] + " · dataset " + group["dataset"][:8])}</option>' for group in report["groups"])
    controls = "".join(f'<label><input class="model-choice" type="checkbox" value="{escape(model)}" checked> {escape(model)}</label>' for model in models)
    notices = "".join(f"<li>{escape(notice)}</li>" for notice in report["notices"])
    definitions = "".join(f"<dt>{escape(label)}</dt><dd>{escape(description)}</dd>" for label, description in EXPLANATIONS.items())
    data = json.dumps(report, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    chart_cards = "".join(f'<section class="chart-card"><h2>{title}</h2><div id="{identifier}" class="chart"></div></section>' for identifier, title in [
        ("quality-chart", "Quality on shared scored IDs"), ("time-chart", "Average translation request time"),
        ("distribution-chart", "Score distribution on shared IDs"), ("scatter-chart", "Quality versus request time"),
    ])
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' data:; connect-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'">
<title>Translation model comparison</title><style>{STYLE}
.page{{max-width:1800px}}.controls,.chart-card,.notice{{background:white;border:1px solid var(--line);border-radius:12px;padding:20px;margin:18px 0}}
.controls label{{display:inline-flex;align-items:center;gap:6px;margin:5px 16px 5px 0}}select,input[type=search]{{font:inherit;padding:8px;max-width:100%}}
.charts{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}}.chart-card{{margin:0}}.chart-card h2{{font-size:18px}}
.chart svg{{width:100%;height:auto;min-height:180px}}.chart text{{font-family:Segoe UI,Arial,sans-serif;fill:var(--ink)}}
th button{{background:transparent;border:0;text-align:left;font:inherit;font-weight:600;cursor:pointer;color:inherit}}[hidden]{{display:none!important}}
.legend span{{display:inline-block;margin:4px 18px 4px 0}}.legend i{{display:inline-block;width:12px;height:12px;border-radius:50%;margin-right:6px}}
dt{{font-weight:600}}dd{{margin-bottom:10px}}.notice{{border-left:4px solid #d99024}}td:last-child a{{white-space:nowrap}}
@media(max-width:1000px){{.charts{{grid-template-columns:1fr}}}}@media print{{.controls,.toolbar{{display:none}}.chart-card{{break-inside:avoid}}}}
</style></head><body><main class="page"><header class="topbar"><div><div class="eyebrow">TRANSLATION BENCHMARK</div><h1>Model comparison</h1></div>
<nav class="downloads"><a href="summary.csv" download>Summary CSV</a><a href="segments.csv" download>Per-ID CSV</a><a href="comparison.json" download>Detailed JSON</a></nav></header>
<p>{len(models)} models · {len(report['sources'])} saved workflows · {len(report['entries'])} instruction runs. Generated {escape(report['created_at_utc'])}.</p>
<p>Each comparison group uses the same input IDs/text/references, instruction text, COMET model, output limit, temperature and seed. Charts and rankings compare the selected group only. Model runtime, quantization and warm-up can still affect timing; these reports do not establish statistical significance.</p>
<div class="controls"><label>Comparison group <select id="group-choice">{options}</select></label><p id="group-details"></p>
<fieldset><legend>Visible models</legend>{controls}</fieldset><div class="legend" id="legend"></div></div>
<details class="notice" {'open' if notices else ''}><summary>Workflow notes ({len(report['notices'])})</summary><ul>{notices or '<li>No workflow warnings.</li>'}</ul></details>
<div class="charts">{chart_cards}</div><div class="toolbar"><input id="table-search" type="search" placeholder="Search tables by model, ID, category or status" aria-label="Search tables"><button id="print-report" type="button">Print / Save PDF</button></div>
<article><h2>Performance comparison</h2><p>Shared-ID means use IDs scored by every entry that has scores in the group. Unscored entries remain visible but are excluded from that intersection and from rankings. A dash means unavailable. Preservation rates are fractions from 0 to 1.</p>{performance_table}
<h2>Paired model comparisons</h2><p>Each pair uses its own shared scored IDs. Positive A − B favors A. Wins and ties compare raw scores exactly, without a significance threshold.</p>{paired_table}
<details><summary>Category performance</summary><p>Category means use each entry's available scores; compare coverage before interpreting differences. Small categories may contain a single segment.</p>{category_table}</details>
<details><summary>Column guide</summary><dl>{definitions}</dl></details></article>
<footer>Source reports, snapshots, translations, scores and logs are copied under assets/. Scores are not accuracy percentages. No translation or COMET inference was run to create this comparison.</footer></main>
<script id="comparison-data" type="application/json">{data}</script><script>{SCRIPT}</script></body></html>'''


SCRIPT = r"""
(() => {
  'use strict';
  const data = JSON.parse(document.getElementById('comparison-data').textContent);
  const models = [...new Set(data.entries.map(row => row.model))].sort();
  const palette = ['#245bd7','#b44b22','#00816e','#8d46b8','#b47900','#287da1','#c23967'];
  const color = model => palette[models.indexOf(model) % palette.length];
  const valid = value => typeof value === 'number' && Number.isFinite(value);
  const fmt = value => valid(value) ? value.toFixed(6).replace(/0+$/, '').replace(/\.$/, '') : 'Unavailable';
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
  function rowLabel(row) { return `${row.id} · ${row.model}`; }
  function barChart(id, entries, field, title) {
    const height = Math.max(150, entries.length*48+80), svg = chart(id,height,title);
    const values = entries.map(row => row.statistics[field]).filter(valid);
    const x = axes(svg,Math.min(0,...values),Math.max(0,...values)||1,15,height-50);
    entries.forEach((row,index) => {
      const y=30+index*48, value=row.statistics[field];
      label(svg,350,y+10,rowLabel(row),'end');
      if (!valid(value)) { label(svg,380,y+10,'Unavailable'); return; }
      const rectangle=node('rect',{x:Math.min(x(0),x(value)),y:y-9,width:Math.max(1,Math.abs(x(value)-x(0))),height:26,fill:color(row.model),rx:3});
      svg.append(tooltip(rectangle,`${rowLabel(row)}: ${fmt(value)}`));
    });
    if (!entries.length) label(svg,30,55,'No visible entries.');
  }
  function distribution(entries, group) {
    const common=new Set(group.common_scored_ids), height=Math.max(150,entries.length*48+80);
    const svg=chart('distribution-chart',height,'Score distribution on shared IDs');
    const lists=entries.map(row => row.segments.filter(segment=>common.has(segment.id)&&valid(segment.comet_score)).map(segment=>segment.comet_score).sort((a,b)=>a-b));
    const all=lists.flat(), x=axes(svg,Math.min(0,...all),Math.max(1,...all),15,height-50);
    const quantile=(values,p)=>{const index=(values.length-1)*p,lo=Math.floor(index); return values[lo]+(values[Math.ceil(index)]-values[lo])*(index-lo);};
    entries.forEach((row,index)=>{
      const y=30+index*48, values=lists[index]; label(svg,350,y+10,rowLabel(row),'end');
      if (!values.length) {label(svg,380,y+10,'Unavailable');return;}
      const [minimum,q1,middle,q3,maximum]=[values[0],quantile(values,.25),quantile(values,.5),quantile(values,.75),values[values.length-1]];
      const groupNode=node('g');
      groupNode.append(node('line',{x1:x(minimum),x2:x(maximum),y1:y,y2:y,stroke:color(row.model),'stroke-width':3}));
      groupNode.append(node('rect',{x:x(q1),y:y-12,width:Math.max(1,x(q3)-x(q1)),height:24,fill:color(row.model),opacity:.65}));
      for (const value of [minimum,middle,maximum]) groupNode.append(node('line',{x1:x(value),x2:x(value),y1:y-14,y2:y+14,stroke:'#17243a','stroke-width':2}));
      svg.append(tooltip(groupNode,`${rowLabel(row)}: min ${fmt(minimum)}, Q1 ${fmt(q1)}, median ${fmt(middle)}, Q3 ${fmt(q3)}, max ${fmt(maximum)}; n=${values.length}`));
    });
  }
  function scatter(entries) {
    const svg=chart('scatter-chart',390,'Shared-ID COMET versus average request seconds');
    const points=entries.filter(row=>valid(row.statistics.avg_prompt_time_seconds)&&valid(row.statistics.common_set_mean_comet));
    const maximum=Math.max(1,...points.map(row=>row.statistics.avg_prompt_time_seconds))*1.12;
    const x=axes(svg,0,maximum,20,325,95,940);
    const low=Math.min(0,...points.map(row=>row.statistics.common_set_mean_comet));
    const high=Math.max(1,...points.map(row=>row.statistics.common_set_mean_comet));
    const y=value=>325-(value-low)/(high-low)*290;
    for(let i=0;i<=4;i++){const value=low+(high-low)*i/4;label(svg,80,y(value)+5,fmt(value),'end',15);}
    label(svg,500,385,'Average request time (seconds)','middle');label(svg,95,15,'COMET');
    points.forEach(row=>{
      const px=x(row.statistics.avg_prompt_time_seconds),py=y(row.statistics.common_set_mean_comet);
      svg.append(tooltip(node('circle',{cx:px,cy:py,r:8,fill:color(row.model)}),`${rowLabel(row)}: ${fmt(row.statistics.avg_prompt_time_seconds)} s; COMET ${fmt(row.statistics.common_set_mean_comet)}`));
    });
    if(!points.length)label(svg,180,180,'No entries with both timing and shared-ID scores.');
  }
  function refresh() {
    const selected=document.getElementById('group-choice').value;
    const group=data.groups.find(item=>item.id===selected);
    const visible=new Set([...document.querySelectorAll('.model-choice:checked')].map(input=>input.value));
    const entries=data.entries.filter(row=>row.group===selected&&visible.has(row.model));
    document.getElementById('group-details').textContent=`${group.instruction} · ${group.comet_model} · max tokens ${group.max_tokens} · temperature ${group.temperature} · seed ${group.seed} · ${group.common_scored_ids.length} shared scored IDs across ${group.scored_models} scored models. Other generation/runtime differences may not be recorded.`;
    barChart('quality-chart',entries,'common_set_mean_comet','Mean COMET on shared scored IDs');
    barChart('time-chart',entries,'avg_prompt_time_seconds','Average translation request seconds');
    distribution(entries,group);scatter(entries);
    const query=document.getElementById('table-search').value.toLocaleLowerCase();
    for(const row of document.querySelectorAll('tbody tr')) row.hidden=row.dataset.group!==selected||!JSON.parse(row.dataset.models).every(model=>visible.has(model))||!row.textContent.toLocaleLowerCase().includes(query);
  }
  const legend=document.getElementById('legend');
  for(const model of models){const span=document.createElement('span'),dot=document.createElement('i');dot.style.background=color(model);span.append(dot,document.createTextNode(model));legend.append(span);}
  document.getElementById('group-choice').addEventListener('change',refresh);
  document.querySelectorAll('.model-choice').forEach(input=>input.addEventListener('change',refresh));
  document.getElementById('table-search').addEventListener('input',refresh);
  document.getElementById('print-report').addEventListener('click',()=>window.print());
  for(const table of document.querySelectorAll('table')) for(const [index,header] of [...table.tHead.rows[0].cells].entries()) header.querySelector('button').addEventListener('click',()=>{
    const ascending=header.getAttribute('aria-sort')!=='ascending';
    table.querySelectorAll('th').forEach(cell=>cell.removeAttribute('aria-sort'));header.setAttribute('aria-sort',ascending?'ascending':'descending');
    const rows=[...table.tBodies[0].rows];
    rows.sort((a,b)=>{const first=a.cells[index].textContent.trim(),second=b.cells[index].textContent.trim();if(first==='—'||second==='—')return first===second?0:first==='—'?1:-1;const numeric=first!==''&&second!==''&&Number.isFinite(Number(first))&&Number.isFinite(Number(second));return(numeric?Number(first)-Number(second):first.localeCompare(second,undefined,{numeric:true}))*(ascending?1:-1);});
    table.tBodies[0].append(...rows);
  });
  refresh();
})();
"""
