"""Build and search the recent-history hierarchy without depending on Tk."""

from dataclasses import dataclass

from src.gui_records import RecentAutomation, RecentComparison, RecentRun, RecentTranslation, friendly_model


HISTORY_PAGE_SIZE = 20


@dataclass(frozen=True)
class HistoryNode:
    key: str
    record: RecentAutomation | RecentComparison | RecentRun | RecentTranslation
    children: tuple = ()


def history_values(record):
    model = " vs ".join(record.models) if isinstance(record, (RecentAutomation, RecentComparison)) else friendly_model(record.model)
    return model, record.dataset, record.status, record.date_label


def build_history(scope, automations, comparisons, runs):
    def build(record, parent=""):
        key = f"{parent}::{record.report}" if parent else str(record.report)
        if isinstance(record, RecentAutomation):
            compared = {run.identity for comparison in record.comparisons for run in comparison.runs}
            members = [*record.comparisons, *(run for run in record.runs if run.identity not in compared)]
            members.sort(key=lambda member: member.started, reverse=True)
        elif isinstance(record, RecentComparison):
            members = record.runs
        elif isinstance(record, RecentRun):
            members = [RecentTranslation(path, record) for path in record.translations]
        else:
            members = []
        return HistoryNode(key, record, tuple(build(member, key) for member in members))

    if scope == "automated":
        roots = list(automations)
    elif scope == "comparisons":
        roots = list(comparisons)
    elif scope == "translations":
        roots = list(runs)
    else:
        nested_comparisons = {comparison.report for automation in automations for comparison in automation.comparisons}
        nested_runs = {run.identity for comparison in comparisons for run in comparison.runs}
        nested_runs.update(run.identity for automation in automations for run in automation.runs)
        roots = [*automations, *(comparison for comparison in comparisons if comparison.report not in nested_comparisons),
                 *(run for run in runs if run.identity not in nested_runs)]
    roots.sort(key=lambda record: record.started, reverse=True)
    return tuple(build(record) for record in roots)


def search_history(nodes, query):
    query = query.strip().casefold()
    if not query:
        return nodes
    matching = []
    for node in nodes:
        text = " ".join((node.record.title, *history_values(node.record))).casefold()
        if query in text:
            matching.append(node)
        else:
            children = search_history(node.children, query)
            if children:
                matching.append(HistoryNode(node.key, node.record, children))
    return tuple(matching)
