"""Export a Markdown benchmark report as a portable, offline HTML folder."""

import argparse
import html
import json
import math
import re
import shutil
import sys
import tempfile
from pathlib import Path
from src.design_system import report_css
from urllib.parse import quote, unquote, urlsplit, urlunsplit
from src.report_dashboard import (
    STYLE as REVIEW_STYLE, SCRIPT as REVIEW_SCRIPT, benchmark_review_data,
    dashboard, header as review_header, json_data,
)


ROOT = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".webp"}

STYLE = """
:root{color-scheme:light;--ink:#17243a;--muted:#607086;--line:#dce4ef;--accent:#245bd7}
*{box-sizing:border-box}html{scroll-behavior:smooth}
body{margin:0;background:#f3f6fb;color:var(--ink);font:15px/1.65 "Segoe UI",Arial,sans-serif}
.page{max-width:1540px;margin:auto;padding:34px}
.topbar{display:flex;justify-content:space-between;align-items:center;gap:20px;margin-bottom:24px}
.eyebrow{font-size:12px;letter-spacing:.14em;font-weight:700;color:var(--accent)}
.downloads{display:flex;gap:10px;flex-wrap:wrap}
.downloads a,button{font:inherit;border:1px solid var(--line);border-radius:8px;background:#fff;
padding:8px 13px;color:var(--ink);text-decoration:none;cursor:pointer}
.downloads a:hover,button:hover{border-color:var(--accent);color:var(--accent)}
.layout{display:grid;grid-template-columns:215px minmax(0,1fr);gap:24px;align-items:start}
aside{position:sticky;top:24px;padding:20px;background:#fff;border:1px solid var(--line);
border-radius:12px;max-height:calc(100vh - 48px);overflow:auto}
aside strong{display:block;font-size:12px;text-transform:uppercase;letter-spacing:.08em;margin-bottom:12px}
aside a{display:block;padding:7px 0;color:var(--muted);font-size:13px;text-decoration:none;overflow-wrap:anywhere}
aside a:hover{color:var(--accent)}
main{min-width:0;background:#fff;border:1px solid var(--line);border-radius:14px;padding:30px}
.toolbar{display:flex;align-items:center;gap:12px;flex-wrap:wrap;padding-bottom:22px;border-bottom:1px solid var(--line)}
.search{flex:1;min-width:200px;font:inherit;border:1px solid var(--line);border-radius:8px;padding:10px 12px}
.search:focus{outline:2px solid #c8d8ff;outline-offset:1px}
#row-count{font-size:12px;color:var(--muted)}
h1{font-size:30px;line-height:1.2;letter-spacing:-.03em;margin:28px 0 20px}
h2{font-size:21px;margin:38px 0 16px;padding-top:22px;border-top:1px solid var(--line);scroll-margin-top:24px}
h3{font-size:17px}p,li{overflow-wrap:anywhere}p{margin:14px 0}
a{color:var(--accent);text-underline-offset:3px}a.unavailable{color:#8a6570;text-decoration:line-through}
code{font:13px/1.6 Consolas,monospace;background:#eff3f9;padding:2px 5px;border-radius:4px}
pre{overflow:auto;padding:18px;background:#132238;color:#e3edf8;border-radius:8px}
pre code{padding:0;background:none;color:inherit}blockquote{margin:20px 0;padding-left:18px;border-left:3px solid #9bb9f4;color:var(--muted)}
.table-wrap{overflow:auto;border:1px solid var(--line);border-radius:9px;margin:20px 0}
table{width:100%;border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}
th{text-align:left;white-space:nowrap;background:#edf3fd;color:#29486e;font-weight:600}
th,td{padding:11px 13px;border-bottom:1px solid #e8edf5;vertical-align:top}
tbody tr:last-child td{border-bottom:0}tbody tr:nth-child(even){background:#f9fbfe}
tbody tr:hover{background:#edf4ff}td{min-width:65px}td:nth-child(2){overflow-wrap:anywhere}
th button{border:0;border-radius:0;padding:0;background:transparent;color:inherit;font:inherit;font-weight:600;text-align:left}
th button:focus-visible{outline:2px solid var(--accent);outline-offset:4px}
th[title] button{text-decoration:underline dotted;text-underline-offset:4px}
th[aria-sort="ascending"] button:after{content:" ↑";color:var(--accent)}
th[aria-sort="descending"] button:after{content:" ↓";color:var(--accent)}
img{max-width:100%;height:auto}.footer{margin-top:24px;font-size:12px;color:var(--muted)}
[hidden]{display:none!important}
@media(max-width:850px){.page{padding:16px}.layout{grid-template-columns:1fr}aside{position:static;max-height:190px}
main{padding:20px}.topbar{align-items:flex-start;flex-direction:column}h1{font-size:25px}}
@media print{@page{size:landscape;margin:12mm}body{background:#fff;font-size:11px}
.page{padding:0;max-width:none}.layout{display:block}aside,.toolbar,.topbar,.footer{display:none}
main{border:0;border-radius:0;padding:0}.table-wrap{overflow:visible;border-radius:0}
table{font-size:9px}th,td{padding:5px;min-width:0}thead{display:table-header-group}
tr{break-inside:avoid}h2{break-after:avoid}a{color:inherit}h1{font-size:23px}
th button:after{display:none}tbody tr[hidden]{display:table-row!important}}
"""

STYLE += report_css()

SCRIPT = r"""
(() => {
  const search = document.getElementById("table-search");
  const count = document.getElementById("row-count");
  const tables = Array.from(document.querySelectorAll("main table"));
  const dataRows = tables.flatMap(table => Array.from(table.tBodies).flatMap(body => Array.from(body.rows)));
  const updateFilter = () => {
    const query = search.value.toLocaleLowerCase().trim();
    let visible = 0;
    for (const row of dataRows) {
      row.hidden = query !== "" && !row.textContent.toLocaleLowerCase().includes(query);
      if (!row.hidden) visible += 1;
    }
    count.textContent = visible + " / " + dataRows.length + " rows";
  };
  const sortValue = value => {
    const text = value.trim();
    if (text === "" || text === "—") return {missing:true};
    if (/^-?\d+(?:\.\d+)?$/.test(text)) return {number:Number(text)};
    const fraction = text.match(/^(\d+)\/(\d+)$/);
    if (fraction && Number(fraction[2]) !== 0) return {number:Number(fraction[1])/Number(fraction[2])};
    return {text:text};
  };
  for (const table of tables) {
    const headers = Array.from(table.querySelectorAll("thead th"));
    headers.forEach((header, index) => {
      header.setAttribute("aria-sort", "none");
      const button = document.createElement("button");
      button.type = "button";
      const explanation = header.getAttribute("title");
      button.title = (explanation ? explanation + "\n\n" : "") + "Click to sort by " + header.textContent.trim();
      button.setAttribute("aria-label", header.textContent.trim() + (explanation ? ". " + explanation : "") + ". Click to sort.");
      while (header.firstChild) button.appendChild(header.firstChild);
      header.appendChild(button);
      button.addEventListener("click", () => {
        const ascending = header.getAttribute("aria-sort") !== "ascending";
        headers.forEach(other => other.setAttribute("aria-sort", "none"));
        header.setAttribute("aria-sort", ascending ? "ascending" : "descending");
        for (const body of table.tBodies) {
          const rows = Array.from(body.rows);
          rows.sort((left, right) => {
            const a = sortValue(left.cells[index]?.textContent || "");
            const b = sortValue(right.cells[index]?.textContent || "");
            if (a.missing || b.missing) return a.missing === b.missing ? 0 : (a.missing ? 1 : -1);
            const comparison = a.number !== undefined && b.number !== undefined
              ? a.number - b.number
              : (a.text ?? String(a.number)).localeCompare(b.text ?? String(b.number), undefined, {numeric:true});
            return ascending ? comparison : -comparison;
          });
          rows.forEach(row => body.appendChild(row));
        }
      });
    });
  }
  document.querySelectorAll("a.unavailable").forEach(link => link.addEventListener("click", event => event.preventDefault()));
  search.addEventListener("input", updateFilter);
  document.getElementById("print-report").addEventListener("click", () => window.print());
  updateFilter();
})();
"""


def latest_report():
    from src.benchmark_runtime import discover_workflows
    candidates = discover_workflows(ROOT / "results", "report.md")
    if not candidates:
        raise FileNotFoundError("No workflow report found. Run run_benchmark.py or specify --input PATH.")
    return max(candidates, key=lambda path: path.stat().st_mtime_ns)


class ArtifactCopier:
    def __init__(self, source_folder, output_folder):
        self.source_folder = source_folder.resolve()
        self.output_folder = output_folder.resolve()
        self.copied = {}
        self.unavailable = set()

    def local_file(self, path):
        resolved = path.resolve()
        if not resolved.is_relative_to(self.source_folder) or not resolved.is_file():
            return None
        if resolved not in self.copied:
            relative = Path("assets") / resolved.relative_to(self.source_folder)
            destination = (self.output_folder / relative).resolve()
            if not destination.is_relative_to(self.output_folder):
                raise ValueError(f"Invalid export destination: {destination}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(resolved, destination)
            self.copied[resolved] = quote(relative.as_posix(), safe="/")
        return self.copied[resolved]

    def rewrite(self, url, image=False):
        parts = urlsplit(url)
        if parts.scheme or parts.netloc:
            if not image and parts.scheme.lower() in {"http", "https", "mailto"}:
                return url
            self.unavailable.add(url)
            return None
        if not parts.path:
            return url if not image else None
        candidate = self.source_folder / unquote(parts.path.replace("\\", "/"))
        if image and candidate.suffix.lower() not in IMAGE_EXTENSIONS:
            self.unavailable.add(url)
            return None
        rewritten = self.local_file(candidate)
        if rewritten is None:
            self.unavailable.add(url)
            return None
        return urlunsplit(("", "", rewritten, parts.query, parts.fragment))


def render_markdown(source_text, copier, column_explanations=None):
    try:
        from markdown_it import MarkdownIt
    except ImportError as error:
        raise RuntimeError("Install the HTML dependency: .\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt") from error
    parser = MarkdownIt("commonmark", {"html": False, "linkify": False}).enable("table")
    parser.renderer.rules["table_open"] = lambda tokens, idx, options, env: '<div class="table-wrap"><table>\n'
    parser.renderer.rules["table_close"] = lambda tokens, idx, options, env: "</table></div>\n"
    tokens = parser.parse(source_text)
    column_explanations = column_explanations or {}
    title, sections, identifiers = "Translation benchmark report", [], set()
    for index, token in enumerate(tokens):
        if token.type == "th_open" and index + 1 < len(tokens):
            explanation = column_explanations.get(tokens[index + 1].content)
            if explanation:
                token.attrSet("title", explanation)
        if token.type == "heading_open" and index + 1 < len(tokens):
            text = tokens[index + 1].content
            base = re.sub(r"[^\w-]+", "-", text.casefold()).strip("-") or "section"
            identifier, suffix = base, 2
            while identifier in identifiers:
                identifier, suffix = f"{base}-{suffix}", suffix + 1
            identifiers.add(identifier)
            token.attrSet("id", identifier)
            if token.tag == "h1":
                title = text
            elif token.tag == "h2":
                sections.append((identifier, text))

    def rewrite_tokens(items):
        for token in items:
            if token.type == "link_open":
                url = token.attrGet("href") or ""
                rewritten = copier.rewrite(url)
                token.attrSet("href", rewritten if rewritten is not None else "#")
                if rewritten is None:
                    token.attrSet("class", "unavailable")
                    token.attrSet("title", "Linked file is missing, unsupported, or outside the source report folder")
                    token.attrSet("aria-disabled", "true")
                elif urlsplit(rewritten).scheme:
                    token.attrSet("rel", "noopener noreferrer")
            elif token.type == "image":
                rewritten = copier.rewrite(token.attrGet("src") or "", image=True)
                if rewritten is None:
                    token.type, token.tag, token.nesting = "text", "", 0
                    token.content = f"[Image unavailable: {token.content}]"
                    token.children, token.attrs = None, {}
                else:
                    token.attrSet("src", rewritten)
            if token.children:
                rewrite_tokens(token.children)
    rewrite_tokens(tokens)
    return parser.renderer.render(tokens, parser.options, {}), title, sections


def _benchmark_charts(metadata):
    """Render portable corpus-score charts when benchmark metadata is available."""
    if not isinstance(metadata, dict):
        return ""
    runs = metadata.get("runs", [])
    if not any(run.get("statistics", {}).get("sacrebleu_scored_segments") for run in runs):
        return ""
    sections = []
    for field, title in (("common_corpus_bleu", "Shared-ID BLEU"), ("common_corpus_chrfpp", "Shared-ID chrF++")):
        height = 60 + len(runs) * 44
        marks = []
        for index, run in enumerate(runs):
            value = run.get("statistics", {}).get(field)
            label = html.escape(f"{run['run_number']}: {run['instruction_variant']}")
            y = 35 + index * 44
            marks.append(f'<text x="10" y="{y}">{label}</text>')
            if isinstance(value, (int, float)) and math.isfinite(value) and 0 <= value <= 100.000000001:
                marks.append(f'<rect x="350" y="{y - 18}" width="{value * 4.5:.3f}" height="25" rx="3" fill="#245bd7"><title>{label}: {value:.4f}</title></rect><text x="{360 + value * 4.5:.3f}" y="{y}">{value:.4f}</text>')
            else:
                marks.append(f'<text x="350" y="{y}">Unavailable</text>')
        sections.append(f'<section><h3>{title}</h3><svg viewBox="0 0 910 {height}" role="img" aria-label="{title}" style="width:100%;font:16px Segoe UI,Arial,sans-serif"><title>{title}</title>{"".join(marks)}<text x="350" y="{height - 5}">0</text><text x="800" y="{height - 5}">100</text></svg></section>')
    return '<p>Corpus scores on the same lexically scored IDs across every run, on a 0 to 100 scale. Missing scores remain unavailable. These are not averages of sentence scores.</p>' + "".join(sections)


def benchmark_charts(metadata):
    if not isinstance(metadata, dict) or not metadata.get("runs"):
        return ""
    from src.classification import REPORT_SCOPES
    charts = []
    for scope in REPORT_SCOPES:
        runs = [{**run, "statistics": run.get("statistics", {}) if scope == "combined" else
                 run.get("statistics", {}).get("by_classification", {}).get(scope, {})} for run in metadata["runs"]]
        content = _benchmark_charts({"runs": runs}) or '<p>No scored inputs available for this classification.</p>'
        charts.append(f'<section><h2>{scope.title()} quality charts</h2>{content}</section>')
    return "".join(charts)


def export_report(source, output_folder=None):
    source = source.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Markdown report not found: {source}")
    text = source.read_text(encoding="utf-8-sig")
    if not text.strip():
        raise ValueError(f"Markdown report is empty: {source}")
    if output_folder is not None:
        output_folder = output_folder.expanduser().resolve()
        if output_folder.exists():
            raise FileExistsError(f"Choose a new export folder; this one already exists: {output_folder}")
    # Check the rendering dependency before creating an export folder.
    from importlib.util import find_spec
    if find_spec("markdown_it") is None:
        raise RuntimeError("Install markdown-it-py with .\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt")
    if output_folder is None:
        # The workflow is already timestamped. Keep exports short enough for nested Windows paths.
        output_folder = Path(tempfile.mkdtemp(prefix="html_report_", dir=source.parent))
    else:
        output_folder.mkdir(parents=True, exist_ok=False)
    copier = ArtifactCopier(source.parent, output_folder)
    column_explanations = {}
    metadata = {}
    metadata_path = source.parent / "report.json"
    if metadata_path.is_file():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
            candidate = metadata.get("column_explanations", {}) if isinstance(metadata, dict) else {}
            if isinstance(candidate, dict):
                column_explanations = {key: value for key, value in candidate.items() if isinstance(key, str) and isinstance(value, str)}
        except (OSError, ValueError):
            pass
    body, title, sections = render_markdown(text, copier, column_explanations)
    downloads = []
    for label, path in (("Markdown", source), ("Statistics CSV", source.parent / "summary.csv"), ("Detailed JSON", source.parent / "report.json")):
        if path.is_file():
            href = copier.local_file(path)
            downloads.append(f'<a href="{html.escape(href, quote=True)}" download>{html.escape(label)}</a>')
    navigation = "".join(f'<a href="#{html.escape(identifier, quote=True)}">{html.escape(label)}</a>' for identifier, label in sections)
    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' data:; connect-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'">
<title>{html.escape(title)}</title>
<style>{STYLE}</style>
</head>
<body>
<div class="page">
<header class="topbar"><div class="eyebrow">TRANSLATION BENCHMARK · HTML REPORT</div><nav class="downloads" aria-label="Download source data">{''.join(downloads)}</nav></header>
<div class="layout">
<aside aria-label="Report sections"><strong>Report sections</strong>{navigation or '<a href="#report-content">Overview</a>'}</aside>
<main>
<div class="toolbar"><input id="table-search" class="search" type="search" placeholder="Filter table rows by instruction, category or ID" aria-label="Filter report tables"><span id="row-count" aria-live="polite"></span><button id="print-report" type="button">Print / Save PDF</button></div>
<article id="report-content">{benchmark_charts(metadata)}{body}</article>
</main>
</div>
<footer class="footer">Converted from {html.escape(source.name)}. Hover over column names for definitions; click to sort. Full-precision measurements remain available in the linked CSV and JSON files.</footer>
</div>
<script>{SCRIPT}</script>
</body>
</html>
"""
    review_data = benchmark_review_data(metadata, source.parent)
    if review_data is not None:
        document = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' data:; connect-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'">
<title>{html.escape(str(metadata['model']))} · Translation benchmark</title><style>{STYLE}\n{REVIEW_STYLE}</style></head>
<body class="review-page">{review_header()}<main class="review-shell">
{dashboard('benchmark-data')}
<nav class="downloads" aria-label="Download source data">{''.join(downloads)}</nav>
<details class="review-technical" id="detailed-statistics"><summary>Detailed statistics, model settings and artifacts</summary>
<aside aria-label="Report sections"><strong>Report sections</strong>{navigation}</aside>
<div class="toolbar"><input id="table-search" class="search" type="search" placeholder="Filter detailed tables by instruction, category or ID" aria-label="Filter report tables"><span id="row-count" aria-live="polite"></span><button id="print-report" type="button">Print / Save PDF</button></div>
<article id="report-content">{benchmark_charts(metadata)}{body}</article></details>
<footer>English → Lithuanian · Values come from the saved benchmark. Corpus BLEU/chrF++ are not percentages of correct translations. Open detailed statistics for P95, coverage, settings snapshots and artifact links.</footer>
</main><script id="benchmark-data" type="application/json">{json_data(review_data)}</script><script>{SCRIPT}</script><script>{REVIEW_SCRIPT}</script></body></html>'''
    destination = output_folder / "report.html"
    destination.write_text(document, encoding="utf-8")
    return destination, len(copier.copied), sorted(copier.unavailable)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Source report.md; defaults to the latest run_benchmark report")
    parser.add_argument("--output-dir", type=Path, help="New folder for the HTML and copied artifacts")
    args = parser.parse_args(argv)
    source = args.input if args.input else latest_report()
    destination, copied, unavailable = export_report(source, args.output_dir)
    print(f"HTML report: {destination}")
    print(f"Copied linked files: {copied}")
    if unavailable:
        print(f"Unavailable/unsupported links or images: {len(unavailable)}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    try:
        sys.exit(main())
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
