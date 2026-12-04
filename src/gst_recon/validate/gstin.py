"""GSTIN format and check-digit validation.

Structure of the 15-character GSTIN:
    1-2   state code (two digits, see `states.STATE_CODES`)
    3-12  PAN of the taxpayer (5 letters, 4 digits, 1 letter)
    13    entity number for the same PAN in the same state (1-9, then A-Z)
    14    'Z' by default
    15    check character (mod-36 algorithm below)

Check character: over the first 14 characters, map each to its index in
0-9A-Z, multiply by an alternating factor 1, 2, 1, 2, ..., and add the
quotient and remainder of each product divided by 36. The check character is
(36 - total mod 36) mod 36, mapped back to 0-9A-Z.
"""

from __future__ import annotations

import re

from gst_recon.validate.states import STATE_CODES

CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_INDEX = {c: i for i, c in enumerate(CHARSET)}

GSTIN_PATTERN = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")
# The 14th character is 'Z' for regular taxpayers; other forms (e.g. TDS/TCS,
# non-resident, UN bodies) use different patterns and are out of scope here.


def check_char(first14: str) -> str:
    """Return the check character for the first 14 characters of a GSTIN."""
    if len(first14) != 14:
        raise ValueError("need exactly 14 characters")
    total = 0
    for i, ch in enumerate(first14.upper()):
        if ch not in _INDEX:
            raise ValueError(f"invalid character {ch!r} in GSTIN")
        product = _INDEX[ch] * (2 if i % 2 else 1)
        total += product // 36 + product % 36
    return CHARSET[(36 - total % 36) % 36]


def normalize_gstin(text: str) -> str:
    """Upper-case and strip whitespace/separators."""
    return re.sub(r"[\s\-./]", "", text).upper()


def gstin_errors(gstin: str | None) -> list[str]:
    """Return a list of human-readable problems; empty means valid."""
    if not gstin:
        return ["GSTIN is empty"]
    g = gstin.strip().upper()
    if len(g) != 15:
        return [f"GSTIN must be 15 characters, got {len(g)}"]
    if not GSTIN_PATTERN.match(g):
        return ["GSTIN does not match the pattern 99AAAAA9999A9Z9"]
    errors = []
    if g[:2] not in STATE_CODES:
        errors.append(f"unknown state code {g[:2]}")
    expected = check_char(g[:14])
    if g[14] != expected:
        errors.append(f"check digit is {g[14]}, expected {expected}")
    return errors


def is_valid_gstin(gstin: str | None) -> bool:
    return not gstin_errors(gstin)


def make_gstin(state_code: str, pan: str, entity: str = "1") -> str:
    """Build a GSTIN with a correct check character."""
    first14 = f"{state_code}{pan}{entity}Z"
    if not re.fullmatch(r"[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z", first14):
        raise ValueError(f"invalid GSTIN parts: {first14!r}")
    return first14 + check_char(first14)


def pan_of(gstin: str) -> str:
    return gstin[2:12]


def state_of(gstin: str) -> str:
    return gstin[:2]


# OCR confusions by position type: letters read as digits and vice versa.
_TO_DIGIT = {
    "O": "0",
    "D": "0",
    "Q": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "S": "5",
    "B": "8",
    "G": "6",
    "T": "7",
}
_TO_ALPHA = {
    v: k
    for k, v in {
        "O": "0",
        "I": "1",
        "Z": "2",
        "S": "5",
        "B": "8",
        "G": "6",
        "T": "7",
        "A": "4",
    }.items()
}
_POSITION_KIND = "DDAAAAADDDDAXZX"  # D digit, A letter, X either, Z literal Z


def repair_gstin(candidate: str) -> str | None:
    """Fix common OCR confusions using the GSTIN structure and check digit.

    Characters are coerced to the type their position requires (e.g. 'O' in a
    digit position becomes '0'). The repair is accepted only if the result has
    a valid check character, so a wrong guess is never returned.
    """
    g = normalize_gstin(candidate)
    if len(g) != 15:
        return None
    out = []
    for ch, kind in zip(g, _POSITION_KIND, strict=True):
        if kind == "D" and not ch.isdigit():
            ch = _TO_DIGIT.get(ch, ch)
        elif kind == "A" and ch.isdigit():
            ch = _TO_ALPHA.get(ch, ch)
        elif kind == "Z" and ch == "2":
            ch = "Z"
        out.append(ch)
    fixed = "".join(out)
    return fixed if is_valid_gstin(fixed) else None
