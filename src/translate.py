"""Translation interface skeleton; implement after choosing the four models.

Planned flow: load configs/models.yaml, validate data/sample.csv, load one model
at a time, translate source text only, and save predictions with run metadata.
Do not pass reference translations to the model.
"""

from collections.abc import Mapping


def translate_text(source: str, model_settings: Mapping[str, object]) -> str:
    """Return a Lithuanian prediction using the selected model's interface.

    Implementation must handle the correct tokenizer/chat template, language
    codes, device, supported generation settings, and output-only decoding.
    Detect inputs/outputs exceeding configured token limits.
    """
    raise NotImplementedError("Select a model and implement its inference adapter.")


if __name__ == "__main__":
    raise SystemExit(
        "Translation is not implemented yet. Select the four models in "
        "configs/models.yaml before adding the inference runtime."
    )
