"""COMET evaluation interface reserved for a later project stage."""

from collections.abc import Mapping, Sequence


def evaluate_translations(
    rows: Sequence[Mapping[str, str]], checkpoint: str
) -> dict[str, object]:
    """Return sentence scores, aggregate scores, and evaluation metadata.

    Choose a COMET checkpoint first and check its required input fields.
    Planned reference-based rows contain source, prediction, and reference.
    Check for missing predictions, duplicate IDs, and mismatched datasets
    before scoring. Preserve IDs and record the checkpoint and package versions.
    """
    raise NotImplementedError("COMET evaluation will be added in a later stage.")


if __name__ == "__main__":
    raise SystemExit("COMET evaluation is planned but not implemented yet.")
