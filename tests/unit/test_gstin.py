import random

import pytest

from gst_recon.synthetic.entities import synthetic_pan
from gst_recon.validate.gstin import (
    check_char,
    gstin_errors,
    is_valid_gstin,
    make_gstin,
    normalize_gstin,
    pan_of,
    repair_gstin,
    state_of,
)
from gst_recon.validate.states import STATE_CODES, state_code_from_text

# Hand-computed synthetic examples (PANs start with the reserved 'ZZ' marker).
# 29 ZZABC1234D 1 Z -> check char computed with the mod-36 algorithm by hand:
VALID = make_gstin("29", "ZZABC1234D", "1")


def test_hand_computed_check_char():
    # values: 2,9,Z=35,Z=35,A=10,B=11,C=12,1,2,3,4,D=13,1,Z=35 with factors 1,2,1,2...
    products = [
        2 * 1,
        9 * 2,
        35 * 1,
        35 * 2,
        10 * 1,
        11 * 2,
        12 * 1,
        1 * 2,
        2 * 1,
        3 * 2,
        4 * 1,
        13 * 2,
        1 * 1,
        35 * 2,
    ]
    total = sum(p // 36 + p % 36 for p in products)
    expected = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"[(36 - total % 36) % 36]
    assert check_char("29ZZABC1234D1Z") == expected
    assert "29ZZABC1234D1Z" + expected == VALID


def test_valid_gstin():
    assert is_valid_gstin(VALID)
    assert is_valid_gstin(VALID.lower())  # case-insensitive input
    assert gstin_errors(VALID) == []
    assert pan_of(VALID) == "ZZABC1234D"
    assert state_of(VALID) == "29"


@pytest.mark.parametrize(
    "bad",
    [
        None,
        "",
        "29ZZABC1234D1Z",
        VALID + "1",
        "29ZZABC1234D0Z5",
        "2AZZABC1234D1Z5",
        "29ZZAB11234D1Z5",
        "29ZZABC1234D1Y5",
    ],
)
def test_invalid_format(bad):
    assert not is_valid_gstin(bad)


def test_every_wrong_check_char_rejected():
    for ch in "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        candidate = VALID[:14] + ch
        assert is_valid_gstin(candidate) == (ch == VALID[14])
    errs = gstin_errors(VALID[:14] + ("0" if VALID[14] != "0" else "1"))
    assert any("check digit" in e for e in errs)


def test_single_character_substitutions_detected():
    """Weighting by 1 or 2 is a bijection mod 36, so every single-character
    substitution in the first 14 characters changes the check character."""
    alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    for pos in range(14):
        for ch in alphabet:
            if ch != VALID[pos]:
                mutated = VALID[:pos] + ch + VALID[pos + 1 :]
                assert check_char(mutated[:14]) != VALID[14], (pos, ch)
                assert not is_valid_gstin(mutated)


def test_unknown_state_code():
    g = make_gstin("29", "ZZABC1234D")
    bad = "00" + g[2:14]
    bad += check_char(bad)
    assert any("state code" in e for e in gstin_errors(bad))


def test_make_gstin_rejects_bad_parts():
    with pytest.raises(ValueError):
        make_gstin("29", "ZZ1234567D")
    with pytest.raises(ValueError):
        make_gstin("29", "ZZABC1234D", "0")
    with pytest.raises(ValueError):
        check_char("SHORT")
    with pytest.raises(ValueError):
        check_char("29ZZABC1234D1@")


def test_normalize_and_repair():
    assert normalize_gstin(" 29 zzabc-1234d.1z" + VALID[14].lower()) == VALID
    # OCR misreads: O for 0 in digits, 5 for S in letters, 2 for Z at position 14
    ocr = VALID.replace("1234", "I234")
    assert repair_gstin(ocr) == VALID
    assert repair_gstin(VALID[:13] + "2" + VALID[14]) == VALID
    assert repair_gstin("short") is None
    # A repair that would not validate is refused rather than guessed.
    wrong = VALID[:14] + ("0" if VALID[14] != "0" else "1")
    assert repair_gstin(wrong) is None


def test_synthetic_pans_and_gstins():
    rng = random.Random(1)
    for _ in range(200):
        pan = synthetic_pan(rng)
        assert pan.startswith("ZZ")
        assert is_valid_gstin(make_gstin(rng.choice(["07", "29", "33"]), pan))


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("29-Karnataka", "29"),
        ("Karnataka (29)", "29"),
        ("Karnataka", "29"),
        ("karnataka", "29"),
        ("Tamil Nadu", "33"),
        ("Orissa", "21"),
        ("Andhra Pradesh", "37"),
        ("Dadra & Nagar Haveli and Daman & Diu", "26"),
        ("07", "07"),
        (None, None),
        ("Atlantis", None),
        ("Code 00", None),
    ],
)
def test_state_code_from_text(text, code):
    assert state_code_from_text(text) == code


def test_state_table():
    assert len(STATE_CODES) >= 38
    assert all(len(k) == 2 and k.isdigit() for k in STATE_CODES)


def test_repair_digit_read_in_letter_position():
    ocr = VALID[:2] + "2" + VALID[3:]  # 'Z' of the PAN read as '2'
    assert repair_gstin(ocr) == VALID
