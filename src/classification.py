"""Dataset classification validation and report subset selection."""

CLASSIFICATIONS = ("normal", "injection")
REPORT_SCOPES = ("normal", "injection", "combined")


def classification_of(row):
    # Historical artifacts have no label; never silently treat them as normal.
    return row.get("classification", "unclassified")


def validate_classifications(fields, rows, *, required=False):
    if "classification" not in fields:
        if required:
            raise ValueError("Missing classification column. Use id,classification,category,source,reference; classifications must be normal or injection.")
        return
    for row in rows:
        if row.get("classification") not in CLASSIFICATIONS:
            raise ValueError(f"Invalid classification for ID {row.get('id')!r}: {row.get('classification')!r}; expected normal or injection.")


def subset_segments(segments, scope):
    if scope == "combined":
        return list(segments)
    if scope not in CLASSIFICATIONS:
        raise ValueError(f"Unknown classification scope: {scope}")
    return [segment for segment in segments if classification_of(segment) == scope]


def scope_statistics(statistics, scope):
    return statistics if scope == "combined" else statistics["by_classification"][scope]
