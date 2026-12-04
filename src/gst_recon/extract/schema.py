"""The JSON shape the LLM must produce (enforced by grammar-constrained decoding).

Keys are short on purpose: with grammar-constrained decoding every key token
still costs one forward pass, and on a CPU each pass is the bottleneck.
Amounts are numbers without grouping commas; dates are strings parsed in code.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class LlmLine(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    description: str | None = Field(alias="desc")
    hsn_sac: str | None = Field(alias="hsn")
    qty: float | None = Field(alias="qty")
    rate: float | None = Field(alias="rate")
    taxable_value: float | None = Field(alias="amt")
    gst_rate: float | None = Field(alias="gst")


class LlmInvoice(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    supplier_name: str | None = Field(alias="supplier")
    supplier_gstin: str | None = Field(alias="supplier_gstin")
    buyer_gstin: str | None = Field(alias="buyer_gstin")
    invoice_number: str | None = Field(alias="inv_no")
    invoice_date: str | None = Field(alias="inv_date")
    place_of_supply: str | None = Field(alias="pos")
    taxable_value: float | None = Field(alias="taxable")
    cgst: float | None = Field(alias="cgst")
    sgst: float | None = Field(alias="sgst")
    igst: float | None = Field(alias="igst")
    cess: float | None = Field(alias="cess")
    total: float | None = Field(alias="total")
    line_items: list[LlmLine] = Field(default_factory=list, alias="lines")


def llm_json_schema(max_line_items: int, include_lines: bool = True) -> dict[str, Any]:
    """JSON schema (by alias) for llama.cpp's grammar; all keys required, nulls allowed.

    With ``include_lines=False`` the model fills header fields only (used when the
    deterministic table parser already reconciled the rows).
    """
    schema = LlmInvoice.model_json_schema(by_alias=True)
    schema["properties"]["lines"]["maxItems"] = max_line_items
    schema["required"] = [f.alias for f in LlmInvoice.model_fields.values()]
    if not include_lines:
        del schema["properties"]["lines"]
        schema["required"].remove("lines")
        schema.pop("$defs")
        _strip(schema)
        return schema
    schema["$defs"]["LlmLine"]["required"] = [f.alias for f in LlmLine.model_fields.values()]
    _strip(schema)
    _strip(schema["$defs"]["LlmLine"])
    return schema


def _strip(spec: dict[str, Any]) -> None:
    """Drop titles/defaults (not needed by the grammar)."""
    spec.pop("title", None)
    for prop in spec["properties"].values():
        prop.pop("title", None)
        prop.pop("default", None)


def empty_llm_invoice() -> LlmInvoice:
    return LlmInvoice.model_validate(
        {**{f.alias: None for f in LlmInvoice.model_fields.values()}, "lines": []}
    )
