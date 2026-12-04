"""Typed, YAML-driven configuration.

`configs/default.yaml` holds every default. A user file (``--config`` or the
``GST_RECON_CONFIG`` environment variable) is deep-merged over it, then the
result is validated by the Pydantic models below. Unknown keys are rejected so
that a typo in a tolerance cannot silently fall back to a default.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"
CONFIG_ENV_VAR = "GST_RECON_CONFIG"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PathsConfig(_Strict):
    data_dir: Path
    db_path: Path
    models_dir: Path
    output_dir: Path
    log_file: Path


class BusinessConfig(_Strict):
    gstin: str | None = Field(default=None, pattern=r"^[0-9A-Z]{15}$")
    name: str | None = None


class PrivacyConfig(_Strict):
    block_network: bool = True


class LoggingConfig(_Strict):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


class IngestConfig(_Strict):
    pdf_render_dpi: int = Field(ge=72, le=600)
    min_text_layer_chars: int = Field(ge=0)
    max_image_side_px: int = Field(ge=500)
    deskew: bool
    correct_rotation: bool
    binarize: bool
    denoise: bool


class TesseractConfig(_Strict):
    lang: str = "eng"
    oem: int = Field(default=1, ge=0, le=3)
    psm: int = Field(default=3, ge=0, le=13)


class OcrConfig(_Strict):
    engine: Literal["tesseract", "rapidocr"]
    tesseract: TesseractConfig
    rapidocr: dict[str, Any] = Field(default_factory=dict)
    low_word_confidence: float = Field(ge=0, le=100)


class LlmConfig(_Strict):
    backend: Literal["llama_cpp", "none"]
    mode: Literal["always", "fallback"] = "always"
    repo_id: str
    revision: str
    filename: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    license: str
    n_ctx: int = Field(ge=512)
    n_threads: int | None = Field(default=None, ge=1)
    temperature: float = Field(ge=0, le=2)
    max_tokens: int = Field(ge=64)
    disable_thinking: bool
    few_shot_examples: int = Field(ge=0)
    max_line_items: int = Field(default=40, ge=1, le=200)


class ConfidenceWeights(_Strict):
    ocr: float = Field(ge=0)
    agreement: float = Field(ge=0)
    validation: float = Field(ge=0)

    @model_validator(mode="after")
    def _sum_to_one(self) -> ConfidenceWeights:
        total = self.ocr + self.agreement + self.validation
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"confidence weights must sum to 1.0, got {total}")
        if self.ocr + self.agreement <= 0:
            raise ValueError("ocr + agreement weights must be positive")
        return self


class ExtractConfig(_Strict):
    confidence_weights: ConfidenceWeights
    consistent_single_source_agreement: float = Field(default=0.75, ge=0, le=1)


class ValidateConfig(_Strict):
    line_tax_tolerance_rupees: float = Field(ge=0)
    total_tolerance_rupees: float = Field(ge=0)
    allowed_gst_rates: list[float]
    max_future_days: int = Field(ge=0)


class BlockingConfig(_Strict):
    max_gstin_edit_distance: int = Field(ge=0, le=15)
    max_amount_ratio_diff: float = Field(ge=0)


class MlMatchConfig(_Strict):
    enabled: bool
    model: Literal["logistic", "lightgbm"]
    threshold: float = Field(ge=0, le=1)
    model_path: Path


class MatchConfig(_Strict):
    date_tolerance_days: int = Field(ge=0)
    amount_tolerance_rupees: float = Field(ge=0)
    amount_tolerance_percent: float = Field(ge=0)
    supplier_name_min_similarity: float = Field(ge=0, le=100)
    strip_fiscal_year_prefix: bool
    blocking: BlockingConfig
    ml: MlMatchConfig
    assignment: Literal["hungarian", "greedy"]


class ItcConfig(_Strict):
    drc01c_threshold_rupees: float = Field(ge=0)
    drc01c_threshold_percent: float = Field(ge=0)
    drc01c_reply_days: int = Field(ge=0)


class ReviewConfig(_Strict):
    field_confidence_threshold: float = Field(ge=0, le=1)
    match_uncertain_band: tuple[float, float]

    @field_validator("match_uncertain_band")
    @classmethod
    def _ordered_band(cls, v: tuple[float, float]) -> tuple[float, float]:
        lo, hi = v
        if not 0 <= lo <= hi <= 1:
            raise ValueError("match_uncertain_band must satisfy 0 <= low <= high <= 1")
        return v


class NoiseConfig(_Strict):
    max_rotation_deg: float = Field(ge=0)
    max_blur_sigma: float = Field(ge=0)
    jpeg_quality_range: tuple[int, int]
    shadow_probability: float = Field(ge=0, le=1)
    perspective_strength: float = Field(ge=0, le=0.3)


class SyntheticConfig(_Strict):
    seed: int
    n_invoices: int = Field(ge=1)
    output_dir: Path
    buyer_state_code: str = Field(pattern=r"^\d{2}$")
    return_period: str = Field(pattern=r"^(0[1-9]|1[0-2])\d{4}$")  # MMYYYY
    n_suppliers: int = Field(ge=1)
    layouts: dict[str, float]
    capture_mix: dict[Literal["digital_pdf", "scanned_pdf", "phone_photo"], float]
    noise: NoiseConfig
    mismatch_rates: dict[str, float]

    @field_validator("layouts", "capture_mix")
    @classmethod
    def _positive_mix(cls, v: dict[str, float]) -> dict[str, float]:
        if not v or any(w < 0 for w in v.values()) or sum(v.values()) <= 0:
            raise ValueError("mix weights must be non-negative and not all zero")
        return v

    @field_validator("mismatch_rates")
    @classmethod
    def _rates_in_range(cls, v: dict[str, float]) -> dict[str, float]:
        if any(not 0 <= r <= 1 for r in v.values()):
            raise ValueError("mismatch rates must be in [0, 1]")
        if sum(v.values()) > 1:
            raise ValueError("mismatch rates must sum to at most 1")
        return v


class TallyConfig(_Strict):
    company_name: str
    purchase_ledger: str
    cgst_ledger: str
    sgst_ledger: str
    igst_ledger: str
    cess_ledger: str
    round_off_ledger: str


class ExportConfig(_Strict):
    tally: TallyConfig


class Settings(_Strict):
    paths: PathsConfig
    business: BusinessConfig = Field(default_factory=BusinessConfig)
    privacy: PrivacyConfig
    logging: LoggingConfig
    ingest: IngestConfig
    ocr: OcrConfig
    llm: LlmConfig
    extract: ExtractConfig
    validate_: ValidateConfig = Field(alias="validate")
    match: MatchConfig
    itc: ItcConfig
    review: ReviewConfig
    synthetic: SyntheticConfig
    export: ExportConfig

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    def resolve(self, path: Path) -> Path:
        """Resolve a config path relative to the project root."""
        return path if path.is_absolute() else PROJECT_ROOT / path

    @property
    def model_path(self) -> Path:
        return self.resolve(self.paths.models_dir) / self.llm.filename


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a new dict with ``override`` merged recursively into ``base``."""
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    return data


def load_settings(
    path: str | Path | None = None, overrides: dict[str, Any] | None = None
) -> Settings:
    """Load defaults, merge an optional user file and overrides, validate."""
    raw = _read_yaml(DEFAULT_CONFIG_PATH)
    user_path = path or os.environ.get(CONFIG_ENV_VAR)
    if user_path:
        raw = deep_merge(raw, _read_yaml(Path(user_path)))
    if overrides:
        raw = deep_merge(raw, overrides)
    return Settings.model_validate(raw)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings, loaded once."""
    return load_settings()
