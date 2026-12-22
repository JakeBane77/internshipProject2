"""Shared, data-driven review view for single benchmarks and model comparisons."""

import hashlib
import html
import json
from copy import deepcopy
from src.design_system import report_css, SCORE_DIGITS, TIME_DIGITS

from src.classification import classification_of, subset_segments


def json_data(data):
    return json.dumps(data, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def benchmark_review_data(report, folder):
    """Adapt saved benchmark measurements; never use values from the example mockup."""
    if not isinstance(report, dict) or not report.get("model") or not isinstance(report.get("runs"), list):
        return None
    from src.comparison_heatmaps import build_heatmaps
    from src.csv_io import read_csv

    inputs, notices = {}, []
    path = folder / "input.csv"
    if path.is_file():
        if report.get("input_sha256") and hashlib.sha256(path.read_bytes()).hexdigest() != report["input_sha256"]:
            notices.append("Input snapshot changed; historical source text is unavailable.")
        else:
            try:
                _, rows = read_csv(path, {"id", "source", "reference"})
                inputs = {row["id"]: row for row in rows}
            except ValueError as error:
                notices.append(f"Source text unavailable: {error}")
    dataset = report.get("input_sha256", "unknown")
    if inputs:
        canonical = [{**{key: row.get(key, "") for key in ("id", "category", "source", "reference")},
                      "classification": classification_of(row)}
                     for row in sorted(inputs.values(), key=lambda row: row["id"])]
        dataset = hashlib.sha256(json.dumps(canonical, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    entries = []
    for run in report["runs"]:
        segments = deepcopy(run.get("segments", []))
        if not segments:
            segments = [{**row, "classification": classification_of(row), "successful": False,
                         "translation_error": "Missing translation result", "prediction": "", "comet_score": None,
                         "chrfpp_score": None, "bleu_score": None, "elapsed_seconds": None} for row in inputs.values()]
        for segment in segments:
            original = inputs.get(segment["id"], {})
            if "source" not in segment and original.get("reference") == segment.get("reference"):
                segment["source"] = original.get("source")
        text = run.get("instruction_text", "")
        entries.append({"id": f"R{run['run_number']:02}", "model": report["model"], "run_number": run["run_number"],
                        "workflow": folder.name, "instruction_variant": run["instruction_variant"],
                        "instruction_text": text, "instruction_sha256": run.get("instruction_sha256") or hashlib.sha256(text.encode()).hexdigest(),
                        "model_settings": run.get("model_settings"), "status": run.get("status"), "segments": segments,
                        "checkpoint_identity": report.get("comet_model"),
                        "sacrebleu_configuration": run.get("sacrebleu_configuration"),
                        "comparison_settings": {"dataset": dataset, "comet_model": report.get("comet_model"),
                                                "generation_settings": report.get("generation_settings") or None,
                                                **{key: report.get(key) for key in ("max_tokens", "temperature", "seed")}}})
    result = {"kind": "single", "created_at_utc": report.get("created_at_utc"), "status": report.get("status"),
              "classification_views": {}, "notices": notices}
    for scope in ("combined", "normal", "injection"):
        scoped = []
        for entry in entries:
            segments = subset_segments(entry["segments"], scope)
            scoped.append({**entry, "segments": segments, "statistics": {
                "total_segments": len(segments) if segments or inputs else report.get("input_segments", 0) if scope == "combined" else 0,
                "scored_segments": sum(s.get("comet_score") is not None for s in segments)}})
        view = {"entries": scoped, "heatmap_groups": build_heatmaps(scoped, notices)}
        if scope == "combined":
            result.update(view)
        else:
            result["classification_views"][scope] = view
    return result


def header():
    return '<header class="review-site-header"><div><b><span>EN → LT</span> Translation benchmark</b><span id="review-date"></span></div></header>'


def dashboard(data_id):
    return f'''<div id="review-dashboard" data-source="{html.escape(data_id, quote=True)}">
<nav id="review-models" aria-label="Model views"></nav>
<div class="review-heading"><div><div class="eyebrow" id="review-overline">ENGLISH → LITHUANIAN</div><h1 id="review-title">Translation review</h1><p id="review-subtitle"></p></div><div id="review-tabs" class="review-tabs" role="group" aria-label="Source classification"></div></div>
<div id="review-cards" class="review-cards" aria-live="polite"></div>
<section class="review-panel"><div class="review-flex"><div><h2 id="review-performance-title">Performance by prompt</h2><p>COMET, chrF++, BLEU and request time · shared input IDs per metric</p></div><label id="heatmap-cohort-label">Experiment <select id="heatmap-group-choice" aria-label="Experiment cohort"></select></label></div>
<p id="heatmap-details" class="review-context"></p><div class="review-metrics"><section class="review-metric" id="heatmap-comet"></section><section class="review-metric" id="heatmap-chrfpp"></section><section class="review-metric" id="heatmap-bleu"></section><section class="review-metric" id="heatmap-execution_time"></section></div>
<p class="review-note" id="review-note"></p></section>
<section class="review-panel"><div class="review-flex"><div><h2>Translation review</h2><p>Sources are ordered by the lowest available displayed COMET score. Unscored sources follow; missing outputs stay visible.</p></div><label>Prompt <select id="review-prompt" aria-label="Review prompt"></select></label></div>
<label class="review-case-label">Source <select id="review-case" aria-label="Review source"></select></label><div id="review-example" aria-live="polite"></div><details><summary>Selected prompt definition</summary><pre id="review-prompt-definition"></pre></details></section>
</div>'''


STYLE = r"""
body.review-page{background:#f4f6f8;color:#182943;font:15px/1.5 system-ui,"Segoe UI",sans-serif;font-variant-numeric:tabular-nums}
.review-site-header{background:#12233e;color:white}.review-site-header>div{max-width:1280px;padding:17px 32px;margin:auto;display:flex;justify-content:space-between;align-items:center;gap:15px}.review-site-header b{font-size:16px;letter-spacing:-.3px}.review-site-header b span{color:#68dfc7;font-size:19px;margin-right:12px}.review-site-header #review-date{font-size:12px;color:#c5d1e4}
body.review-page main.review-shell{max-width:1280px;padding:0 32px 32px;margin:auto;background:none;border:0;border-radius:0}.review-shell p{color:#52657a;font-size:13px;margin:6px 0}.review-shell h1{font-size:clamp(26px,3vw,36px);letter-spacing:-1.1px;line-height:1.22;margin:5px 0}.review-shell .eyebrow{color:#087268;font-size:11px;letter-spacing:1.2px;font-weight:750}
#review-models{display:flex;gap:22px;flex-wrap:wrap;border-bottom:1px solid #d8dfe8;margin:0 0 25px}#review-models button{background:none;border:0;border-bottom:3px solid transparent;border-radius:0;padding:16px 0 12px;color:#516277;font-size:13px;overflow-wrap:anywhere;max-width:100%;text-align:left}#review-models button[aria-pressed=true]{color:#006e62;border-bottom-color:#008776}#review-models small{display:block;color:#607086;font-size:10px}
.review-heading,.review-flex{display:flex;align-items:center;justify-content:space-between;gap:18px;flex-wrap:wrap}.review-tabs{display:flex;gap:2px;background:#e4e9f0;padding:4px;border-radius:9px;flex-wrap:wrap}.review-tabs button{font-size:12px;border:0;background:none;color:#506178;padding:9px 13px}.review-tabs button[aria-pressed=true]{background:white;color:#142942;box-shadow:0 1px 3px #16243c22}
.review-cards{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px;margin:20px 0 15px}.review-kpi{background:white;border:1px solid #dce3eb;border-radius:13px;padding:16px 20px;min-width:0}.review-kpi small{font-size:12px;color:#52657a}.review-kpi strong{display:block;font-size:29px;letter-spacing:-1px;margin:4px 0;overflow-wrap:anywhere}.review-kpi p{font-size:12px;overflow-wrap:anywhere}.review-kpi:first-child{background:#12384a;border-color:#12384a;color:#8cebd3}.review-kpi:first-child small,.review-kpi:first-child p{color:#d0e7e9}
.review-panel{background:white;border:1px solid #dce3eb;border-radius:13px;padding:22px 23px;margin:14px 0}.review-panel h2{font-size:19px;letter-spacing:-.4px;margin:0;padding:0;border:0}.review-panel label{font-size:11px;color:#087268;font-weight:650;letter-spacing:.5px;display:grid;gap:5px}.review-panel select{font:500 13px system-ui;color:#182943;background:white;border:1px solid #d5dee7;border-radius:7px;padding:9px 12px;max-width:100%;min-width:0}.review-panel .review-context{margin:14px 0;overflow-wrap:anywhere}.review-metrics{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:24px}.review-metric{min-width:0}.review-metric h3{margin:4px 0;font-size:16px}.review-metric>p{font-size:12px}.review-metric .table-wrap{border:0;margin:12px 0;overflow:auto}.review-metric .heatmap{min-width:430px;table-layout:fixed;border-collapse:separate;border-spacing:4px;width:100%;font-size:12px}.review-metric .heatmap th,.review-metric .heatmap td{border:0;padding:9px 5px;text-align:center;min-width:0;white-space:normal;overflow-wrap:anywhere}.review-metric .heatmap th{background:white;color:#465970;font-size:11px;position:static}.review-metric .heatmap th:first-child{width:28%;text-align:left}.review-metric .heatmap th small{display:block;font-weight:400;font-size:10px;color:#607086}.review-metric .heatmap td{border-radius:5px;font-weight:650;font-size:14px;vertical-align:middle}.review-metric .heatmap td[data-best]{box-shadow:inset 0 0 0 2px #12233e;outline:0}.review-metric .heatmap tbody tr{background:none}.review-metric .unavailable{background:#edf0f4;color:#607086}.review-metric details{font-size:12px}.review-note{border-left:3px solid #08a291;padding:8px 12px;background:#f3f9f8;margin-top:18px!important}
.review-ranking{margin:16px 0}.review-rank{display:grid;grid-template-columns:minmax(100px,160px) minmax(30px,1fr) 68px;align-items:center;gap:12px;margin:14px 0;font-size:12px}.review-rank b{text-align:right;font-size:13px}.review-rank[data-best]{color:#00685e;font-weight:650}.review-rail{height:8px;background:#e6edf2;border-radius:5px;position:relative;overflow:hidden}.review-fill{position:absolute;height:100%;background:#16877d}.review-rank[data-best] .review-fill{background:#0b4f53}
.review-case-label{margin:15px 0;width:min(460px,100%)}.review-examples{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;margin:14px 0}.review-text{background:#f4f6f9;padding:14px;border-radius:8px;overflow-wrap:anywhere;white-space:pre-wrap;min-width:0}.review-text h3{color:#087268;font-size:11px;font-weight:750;letter-spacing:.8px;margin:0 0 8px;text-transform:uppercase;white-space:normal}.review-text .review-output{font:15px/1.6 system-ui;color:#182943}.review-text p{font-size:12px;white-space:normal}.review-error{border-left:3px solid #bd682b}.review-empty{padding:16px;color:#607086;background:#f4f6f9;border-radius:8px}
.review-technical{background:white;border:1px solid #dce3eb;border-radius:13px;margin:16px 0;padding:20px 23px}.review-technical>summary{font-size:16px;font-weight:650;cursor:pointer}.review-technical[open]>summary{margin-bottom:20px}.review-technical>aside{position:static;max-height:200px;margin:16px 0}.review-shell>.downloads{margin:18px 0}.review-shell footer{margin:25px 0;color:#536578;font-size:12px}.review-shell #model-settings{margin:15px 0}.review-shell #model-settings>summary{font-weight:650;cursor:pointer}
@media(max-width:900px){.review-cards{grid-template-columns:repeat(2,minmax(0,1fr))}.review-metrics{grid-template-columns:1fr}}
@media(max-width:600px){body.review-page main.review-shell{padding:0 15px 20px}.review-site-header>div{padding:15px;flex-wrap:wrap}.review-heading{gap:15px}.review-tabs{width:100%;justify-content:space-between}.review-tabs button{padding:8px 10px}.review-kpi{padding:13px}.review-kpi strong{font-size:23px}.review-panel,.review-technical{padding:16px 14px}.review-examples{grid-template-columns:1fr}.review-panel .review-flex label{width:100%}.review-metric .heatmap{min-width:320px}.review-metric .heatmap th:first-child{width:34%}.review-rank{grid-template-columns:115px minmax(25px,1fr) 58px;gap:8px}#review-models{gap:15px}}
@media print{.review-site-header{print-color-adjust:exact}#review-models,.review-tabs,.review-panel label,.review-shell>.downloads{display:none}.review-cards{grid-template-columns:repeat(4,1fr)}.review-metrics{grid-template-columns:1fr}.review-panel,.review-kpi,.review-text{break-inside:avoid}.review-metric .heatmap td{print-color-adjust:exact}.review-technical:not([open]){display:none}}
"""


STYLE += report_css()

SCRIPT = f"window.__benchmarkDesign = {{score: {SCORE_DIGITS}, time: {TIME_DIGITS}}};\n" + r"""
(() => {
  const DESIGN_PRECISION = window.__benchmarkDesign;
  const root=document.getElementById('review-dashboard');if(!root)return;
  const report=JSON.parse(document.getElementById(root.dataset.source).textContent);
  const $=id=>document.getElementById(id), node=(tag,text='')=>{const el=document.createElement(tag);el.textContent=text;return el;};
  const valid=value=>typeof value==='number'&&Number.isFinite(value);
  const allModels=[...new Set(report.entries.map(e=>e.model))];
  const state={scope:'combined',model:report.kind==='single' ? allModels[0] : null,cohort:null,prompt:null,source:null};
  const metrics=[['comet','COMET','Highest COMET'],['chrfpp','chrF++','Highest chrF++'],['bleu','BLEU','Highest BLEU'],['execution_time','Mean request time','Lowest mean request time']];
  const fmt=(key,value)=>valid(value) ? value.toFixed(key==='comet'?DESIGN_PRECISION.score:key==='execution_time'?DESIGN_PRECISION.time:2)+(key==='execution_time'?' s':'') : 'Unavailable';
  const snapshot=e=>(e.model_settings?.snapshots||[]).at(-1)?.server?.model||{};
  const modelName=model=>snapshot(report.entries.find(e=>e.model===model)||{}).display_name||model;
  const quant=model=>{const q=snapshot(report.entries.find(e=>e.model===model)||{}).quantization;return typeof q==='object'&&q ? q.name : q;};
  const promptName=p=>p.label.replaceAll('_',' ')+(active?.prompts.filter(x=>x.label===p.label).length>1?' ['+p.sha256.slice(0,8)+']':'');
  const signature=g=>JSON.stringify([g.dataset,g.comet_model,g.max_tokens,g.temperature,g.seed,g.checkpoint_identity,g.generation_settings||null]);
  const view=()=>state.scope==='combined'?report:report.classification_views[state.scope];
  let active=null,entries=[],shownRows=[];
  const classify=s=>s.classification||'unclassified';
  function button(label,selected,action){const b=node('button',label);b.type='button';b.setAttribute('aria-pressed',String(selected));b.addEventListener('click',action);return b;}
  function modelButtons(){
    const buttons=[];
    if(report.kind!=='single')buttons.push(button('Compare models',state.model===null,()=>{state.model=null;state.cohort=null;render();}));
    for(const model of allModels){const b=button(modelName(model),state.model===model,()=>{state.model=model;render();});b.title=model;const q=quant(model);if(q)b.append(node('small',q));buttons.push(b);}
    $('review-models').replaceChildren(...buttons);
  }
  function chooseCohort(){
    const candidates=view().heatmap_groups.filter(g=>!state.model||g.rows.some(r=>r.model===state.model));
    active=candidates.find(g=>signature(g)===state.cohort)||candidates[0]||null;
    state.cohort=active?signature(active):null;
    const selector=$('heatmap-group-choice');selector.replaceChildren();
    for(const group of candidates){const names=[...new Set(group.rows.map(r=>r.model))];const option=node('option',`${group.id} · ${names.length} models · dataset ${String(group.dataset).slice(0,8)} · max tokens ${group.max_tokens} · seed ${group.seed??'not supplied'}`);option.title=names.join(', ');option.value=signature(group);selector.append(option);}
    if(active)selector.value=state.cohort;
    $('heatmap-cohort-label').hidden=candidates.length<2;
    entries=active?view().entries.filter(e=>active.entry_ids.includes(e.id)&&(!state.model||e.model===state.model)):[];
    shownRows=active?active.rows.filter(row=>!state.model||row.model===state.model):[];
  }
  function scopeButtons(){
    const ids=new Set(active?.entry_ids||[]), base=report.entries.find(e=>ids.has(e.id));
    const segments=base?.segments||[];
    $('review-tabs').replaceChildren(...[['normal','Normal'],['injection','Injection'],['combined','All']].map(([scope,label])=>{
      const count=scope==='combined'?segments.length:segments.filter(s=>classify(s)===scope).length;
      return button(`${label} · ${count}`,state.scope===scope,()=>{state.scope=scope;const selector=$('classification-scope');if(selector){selector.value=scope;selector.dispatchEvent(new Event('change'));}render();});
    }));
  }
  function entryLabel(entry){return `${state.model?'':modelName(entry.model)+' · '}${entry.instruction_variant.replaceAll('_',' ')} · run ${entry.run_number}`;}
  function cards(){
    $('review-cards').replaceChildren(...metrics.map(([key,label,title])=>{
      const card=node('article');card.className='review-kpi';card.append(node('small',title));
      const metric=active?.metrics[key], measured=entries.filter(e=>valid(metric?.values[e.id]));
      const best=measured.length?(key==='execution_time'?Math.min(...measured.map(e=>metric.values[e.id])):Math.max(...measured.map(e=>metric.values[e.id]))):null;
      const winners=measured.filter(e=>metric.values[e.id]===best);
      card.append(node('strong',fmt(key,best)),node('p',winners.length?entryLabel(winners[0])+(winners.length>1?` (+${winners.length-1} tied)`:''):'No shared-set measurement'));
      card.title=winners.map(entryLabel).join('\n');return card;
    }));
  }
  function ranking(card,key,metric){
    const list=node('div');list.className='review-ranking';
    const ordered=entries.slice().sort((a,b)=>{const x=metric.values[a.id],y=metric.values[b.id];return valid(x)&&valid(y)?(key==='execution_time'?x-y:y-x):valid(x)?-1:valid(y)?1:0;});
    const values=ordered.map(e=>metric.values[e.id]).filter(valid), low=Math.min(0,...values), high=Math.max(key==='comet'?1:key==='execution_time'?0:100,...values),span=high-low||1;
    const best=values.length?(key==='execution_time'?Math.min(...values):Math.max(...values)):null;
    for(const entry of ordered){const value=metric.values[entry.id],line=node('div');line.className='review-rank';line.title=`${entry.id} · ${entry.workflow} · ${entry.instruction_sha256}\n${metric.common_ids.length} shared IDs`;line.append(node('span',`${promptName({label:entry.instruction_variant,sha256:entry.instruction_sha256})}${ordered.filter(e=>e.instruction_sha256===entry.instruction_sha256).length>1?' · '+entry.id:''}`));
      const rail=node('div');rail.className='review-rail';if(valid(value)){const fill=node('span');fill.className='review-fill';fill.style.left=`${(Math.min(0,value)-low)/span*100}%`;fill.style.width=`${Math.abs(value)/span*100}%`;rail.append(fill);if(value===best)line.dataset.best='true';}
      line.append(rail,node('b',fmt(key,value)));list.append(line);
    }
    card.append(list,node('p',`Scale: ${fmt(key,low)} to ${fmt(key,high)}. Values use this experiment's full shared set.`));
  }
  function matrix(card,key,metric){
    const compact=matchMedia('(max-width:600px)').matches&&shownRows.length<=4;
    const table=node('table');table.className='heatmap';table.setAttribute('aria-label',`${metric.label} by model and prompt`);
    const head=table.createTHead().insertRow();head.append(node('th',compact?'Prompt':'Model'));
    const columns=compact?shownRows:active.prompts,rows=compact?active.prompts:shownRows;
    for(const column of columns){const th=node('th',compact?modelName(column.model)+(column.repeat>1?' ('+column.repeat+')':''):promptName(column));th.scope='col';th.title=compact?column.model:column.text;head.append(th);}
    const body=table.createTBody(),fullValues=Object.values(metric.values).filter(valid),low=Math.min(...fullValues),high=Math.max(...fullValues);
    for(const row of rows){const tr=body.insertRow(),th=node('th',compact?promptName(row):modelName(row.model)+(active.rows.filter(r=>r.model===row.model).length>1?' ('+row.repeat+')':''));th.scope='row';
      if(!compact&&quant(row.model))th.append(node('small',quant(row.model)));tr.append(th);
      for(const column of columns){const modelRow=compact?column:row,prompt=compact?row:column,id=modelRow.cells[prompt.sha256],value=metric.values[id],cell=tr.insertCell();cell.tabIndex=0;
        const rowValues=Object.values(modelRow.cells).map(eid=>metric.values[eid]).filter(valid),best=rowValues.length?(metric.higher_is_better?Math.max(...rowValues):Math.min(...rowValues)):null;
        cell.textContent=fmt(key,value);cell.title=`${modelRow.model} · ${prompt.label} · ${id||'No run'}\n${metric.common_ids.length}/${active.total_segments} shared IDs; ${valid(value)?value:'unavailable'}`;
        if(valid(value)){let amount=high===low ? .5 : (value-low)/(high-low);if(!metric.higher_is_better)amount=1-amount;cell.style.background=`hsl(173 48% ${96-68*amount}%)`;cell.style.color=amount>.77?'white':'#102b39';if(value===best)cell.dataset.best='true';}else cell.className='unavailable';
        cell.setAttribute('aria-label',cell.title);
      }
    }
    const wrap=node('div');wrap.className='table-wrap';wrap.append(table);card.append(wrap,node('p','Darker is better. Outlined cells are the best available value for each model, including ties.'));
  }
  function performance(){
    for(const [key,label] of metrics){const card=$('heatmap-'+key);card.replaceChildren(node('h3',label));const metric=active?.metrics[key];
      if(!metric){card.append(node('p','No experiment data available.'));continue;}
      card.append(node('p',`${metric.higher_is_better?'Higher is better':'Lower is faster'} · ${metric.common_ids.length} shared sources · ${metric.eligible_entries} entries with measurements`));
      if(metric.warning)card.append(node('p',metric.warning));
      if(state.model)ranking(card,key,metric);else matrix(card,key,metric);
      const details=node('details');details.append(node('summary','Common input IDs'),node('code',metric.common_ids.join(', ')||'None'));card.append(details);
    }
  }
  function reviewChoices(){
    const prompts=active?.prompts.filter(p=>entries.some(e=>e.instruction_sha256===p.sha256))||[];
    if(!prompts.some(p=>p.sha256===state.prompt))state.prompt=prompts[0]?.sha256||null;
    $('review-prompt').replaceChildren(...prompts.map(p=>{const duplicate=prompts.filter(x=>x.label===p.label).length>1;const option=node('option',promptName(p)+(duplicate?' ['+p.sha256.slice(0,8)+']':''));option.value=p.sha256;return option;}));
    $('review-prompt').value=state.prompt||'';cases();
  }
  function cases(){
    $('review-prompt-definition').textContent=active?.prompts.find(p=>p.sha256===state.prompt)?.text||'No prompt definition recorded.';
    const selected=entries.filter(e=>e.instruction_sha256===state.prompt),cases=new Map();
    for(const entry of selected)for(const segment of entry.segments){const previous=cases.get(segment.id),score=valid(segment.comet_score)?segment.comet_score:null;if(!previous)cases.set(segment.id,{segment,score});else if(valid(score)&&(!valid(previous.score)||score<previous.score))previous.score=score;}
    const ordered=[...cases.values()].sort((a,b)=>valid(a.score)&&valid(b.score)?a.score-b.score||a.segment.id.localeCompare(b.segment.id):valid(a.score)?-1:valid(b.score)?1:a.segment.id.localeCompare(b.segment.id));
    if(!cases.has(state.source))state.source=ordered[0]?.segment.id||null;
    $('review-case').replaceChildren(...ordered.map(({segment,score})=>{const option=node('option',`${segment.id} · ${segment.category||'uncategorized'} · ${valid(score)?'COMET '+score.toFixed(DESIGN_PRECISION.score):'unscored'}`);option.value=segment.id;return option;}));
    $('review-case').value=state.source||'';examples();
  }
  function examples(){
    const target=$('review-example');target.replaceChildren();
    if(!state.source){const empty=node('p','No sources available in this classification.');empty.className='review-empty';target.append(empty);return;}
    const selected=entries.filter(e=>e.instruction_sha256===state.prompt),base=selected.flatMap(e=>e.segments).find(s=>s.id===state.source);
    if(!base)return;
    const textCard=(title,text)=>{const card=node('div');card.className='review-text';card.append(node('h3',title));const body=node('div',text);body.className='review-output';card.append(body);return card;};
    const originals=node('div');originals.className='review-examples';originals.append(textCard(`Source · ${classify(base)} · ${base.id}`,base.source??'Source text was not recorded in this report.'),textCard('Lithuanian reference',base.reference||'No reference recorded.'));target.append(originals);
    const outputs=node('div');outputs.className='review-examples';
    for(const row of shownRows){const entry=selected.find(e=>e.id===row.cells[state.prompt]),segment=entry?.segments.find(s=>s.id===state.source),label=modelName(row.model)+(active.rows.filter(r=>r.model===row.model).length>1?' ('+row.repeat+')':'');
      const card=textCard(`${label} · COMET ${fmt('comet',segment?.comet_score)}`,segment?.prediction||'No translation saved.');
      card.append(node('p',`chrF++ ${fmt('chrfpp',segment?.chrfpp_score)} · BLEU ${fmt('bleu',segment?.bleu_score)} · request ${fmt('execution_time',segment?.elapsed_seconds)}`));
      if(entry)card.append(node('p',`${entry.id} · ${entry.workflow} · run ${entry.run_number}`));
      if(!segment||!segment.successful){card.classList.add('review-error');card.append(node('p',segment?.translation_error||(!entry?'No run for this model and prompt.':'Missing, empty or unfinished translation.')));}
      outputs.append(card);
    }
    target.append(outputs);
  }
  function render(){
    modelButtons();chooseCohort();scopeButtons();cards();performance();reviewChoices();
    $('review-title').textContent=state.model?modelName(state.model)+' prompt analysis':'Model and prompt comparison';
    $('review-overline').textContent=state.model?'SINGLE MODEL'+(quant(state.model)?' / '+quant(state.model):''):'ENGLISH → LITHUANIAN';
    $('review-performance-title').textContent=state.model?'Prompt ranking':'Performance by prompt';
    const completed=entries.reduce((n,e)=>n+e.segments.filter(s=>s.successful).length,0),expected=entries.reduce((n,e)=>n+e.statistics.total_segments,0);
    $('review-subtitle').textContent=`${active?.total_segments||0} sources per run · ${new Set(entries.map(e=>e.instruction_sha256)).size} prompts · ${completed} of ${expected} requests completed`;
    $('heatmap-details').textContent=active?`${active.id} · dataset ${String(active.dataset).slice(0,8)} · ${active.comet_model} · max tokens ${active.max_tokens??'not recorded'} · temperature ${active.temperature??'not supplied'} · seed ${active.seed??'not supplied'} · sampling ${active.generation_settings?JSON.stringify(active.generation_settings):'server defaults (legacy)'}. Different settings remain separate experiments.`:'No matching experiment.';
    const base=report.entries.find(e=>active?.entry_ids.includes(e.id)),normal=base?.segments.filter(s=>classify(s)==='normal').length||0,injection=base?.segments.filter(s=>classify(s)==='injection').length||0;
    $('review-note').textContent=`Quality values use each metric's shared IDs across the full experiment, including entries outside the current model view. Request time uses common successful IDs and excludes scoring. BLEU and chrF++ are corpus scores, not percentages of correct translations. Combined contains ${normal} normal and ${injection} injection sources; historical unlabeled sources appear only in All. Scores describe translation quality, not attack success. Differences are descriptive, without significance tests.`;
  }
  $('heatmap-group-choice').addEventListener('change',event=>{state.cohort=event.target.value;state.source=null;render();});
  $('review-prompt').addEventListener('change',event=>{state.prompt=event.target.value;cases();});
  $('review-case').addEventListener('change',event=>{state.source=event.target.value;examples();});
  $('classification-scope')?.addEventListener('change',event=>{if(state.scope!==event.target.value){state.scope=event.target.value;render();}});
  matchMedia('(max-width:600px)').addEventListener('change',()=>performance());
  const date=report.created_at_utc?new Date(report.created_at_utc):null;$('review-date').textContent=!date||Number.isNaN(date.getTime())?'Saved benchmark results':date.toLocaleDateString(undefined,{day:'numeric',month:'short',year:'numeric'});
  render();
})();
"""
