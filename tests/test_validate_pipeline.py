import json
from pathlib import Path

from trajgym.cli.validate_pipeline import _model_requires_qwen_fast_path


def _write_model_config(path: Path, *, model_type: str, architectures: list[str]) -> Path:
    path.mkdir()
    (path / "config.json").write_text(
        json.dumps(
            {
                "model_type": model_type,
                "architectures": architectures,
            }
        )
    )
    return path


def test_model_requires_qwen_fast_path_for_qwen35(tmp_path):
    model_dir = _write_model_config(
        tmp_path / "qwen35",
        model_type="qwen3_5",
        architectures=["Qwen3_5ForCausalLM"],
    )
    warnings: list[str] = []

    assert _model_requires_qwen_fast_path(str(model_dir), warnings) is True
    assert warnings == []


def test_model_requires_qwen_fast_path_skips_mistral(tmp_path):
    model_dir = _write_model_config(
        tmp_path / "mistral",
        model_type="mistral",
        architectures=["MistralForCausalLM"],
    )
    warnings: list[str] = []

    assert _model_requires_qwen_fast_path(str(model_dir), warnings) is False
    assert warnings == []


def test_model_requires_qwen_fast_path_warns_without_model():
    warnings: list[str] = []

    assert _model_requires_qwen_fast_path(None, warnings) is False
    assert warnings
