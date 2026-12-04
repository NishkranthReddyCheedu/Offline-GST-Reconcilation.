from pathlib import Path

import pytest
from pydantic import ValidationError

from gst_recon.core.config import (
    CONFIG_ENV_VAR,
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    deep_merge,
    load_settings,
)


def test_defaults_load_and_are_frozen():
    s = load_settings()
    assert s.ocr.engine == "tesseract"
    assert s.llm.backend == "llama_cpp"
    assert s.validate_.line_tax_tolerance_rupees == 1.0
    assert s.privacy.block_network is True
    with pytest.raises(ValidationError):
        s.ocr.engine = "rapidocr"  # type: ignore[misc]


def test_default_file_lives_in_configs():
    assert DEFAULT_CONFIG_PATH == PROJECT_ROOT / "configs" / "default.yaml"
    assert DEFAULT_CONFIG_PATH.is_file()


def test_legal_thresholds_are_flagged_for_verification():
    text = DEFAULT_CONFIG_PATH.read_text()
    for key in ("drc01c_threshold_rupees", "drc01c_threshold_percent", "allowed_gst_rates"):
        idx = text.index(key)
        # A VERIFY comment must appear in the block just above each legal value.
        assert "VERIFY" in text[max(0, idx - 600) : idx], key


def test_deep_merge_is_recursive_and_pure():
    base = {"a": {"b": 1, "c": 2}, "d": 3}
    out = deep_merge(base, {"a": {"b": 10}})
    assert out == {"a": {"b": 10, "c": 2}, "d": 3}
    assert base["a"]["b"] == 1


def test_user_file_overrides(tmp_path: Path):
    f = tmp_path / "user.yaml"
    f.write_text("match:\n  date_tolerance_days: 7\n")
    s = load_settings(f)
    assert s.match.date_tolerance_days == 7
    assert s.match.amount_tolerance_rupees == 10.0  # untouched default


def test_env_var_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    f = tmp_path / "env.yaml"
    f.write_text("ocr:\n  engine: rapidocr\n")
    monkeypatch.setenv(CONFIG_ENV_VAR, str(f))
    assert load_settings().ocr.engine == "rapidocr"


@pytest.mark.parametrize(
    "override",
    [
        {"match": {"date_tolerance_dayz": 3}},  # typo -> unknown key
        {"ocr": {"engine": "magic"}},
        {"extract": {"confidence_weights": {"ocr": 0.5, "agreement": 0.5, "validation": 0.5}}},
        {"extract": {"confidence_weights": {"ocr": 0, "agreement": 0, "validation": 1}}},
        {"review": {"match_uncertain_band": [0.8, 0.2]}},
        {"synthetic": {"mismatch_rates": {"a": 0.7, "b": 0.6}}},
        {"synthetic": {"layouts": {"classic": -1}}},  # negative weight
        {"llm": {"sha256": "not-a-hash"}},
    ],
)
def test_invalid_config_rejected(override):
    with pytest.raises(ValidationError):
        load_settings(overrides=override)


def test_non_mapping_yaml_rejected(tmp_path: Path):
    f = tmp_path / "bad.yaml"
    f.write_text("- 1\n- 2\n")
    with pytest.raises(ValueError, match="mapping"):
        load_settings(f)


def test_resolve_relative_and_absolute(tmp_path: Path):
    s = load_settings()
    assert s.resolve(Path("data")) == PROJECT_ROOT / "data"
    assert s.resolve(tmp_path) == tmp_path
    assert s.model_path.name == s.llm.filename
