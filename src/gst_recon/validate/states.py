"""GST state / union-territory codes (first two digits of a GSTIN).

VERIFY against the current GSTN state-code list. Code 25 (Daman and Diu) was
merged into 26 in 2020 but is kept so that older GSTINs still validate.
"""

from __future__ import annotations

import re

STATE_CODES: dict[str, str] = {
    "01": "Jammu and Kashmir",
    "02": "Himachal Pradesh",
    "03": "Punjab",
    "04": "Chandigarh",
    "05": "Uttarakhand",
    "06": "Haryana",
    "07": "Delhi",
    "08": "Rajasthan",
    "09": "Uttar Pradesh",
    "10": "Bihar",
    "11": "Sikkim",
    "12": "Arunachal Pradesh",
    "13": "Nagaland",
    "14": "Manipur",
    "15": "Mizoram",
    "16": "Tripura",
    "17": "Meghalaya",
    "18": "Assam",
    "19": "West Bengal",
    "20": "Jharkhand",
    "21": "Odisha",
    "22": "Chhattisgarh",
    "23": "Madhya Pradesh",
    "24": "Gujarat",
    "25": "Daman and Diu",
    "26": "Dadra and Nagar Haveli and Daman and Diu",
    "27": "Maharashtra",
    "28": "Andhra Pradesh (before reorganisation)",
    "29": "Karnataka",
    "30": "Goa",
    "31": "Lakshadweep",
    "32": "Kerala",
    "33": "Tamil Nadu",
    "34": "Puducherry",
    "35": "Andaman and Nicobar Islands",
    "36": "Telangana",
    "37": "Andhra Pradesh",
    "38": "Ladakh",
    "97": "Other Territory",
    "99": "Centre Jurisdiction",
}

_NAME_TO_CODE = {re.sub(r"[^a-z]", "", v.lower()): k for k, v in STATE_CODES.items()}
_NAME_TO_CODE["andhrapradesh"] = "37"  # the current code wins over the pre-2014 one
_ALIASES = {
    "orissa": "21",
    "pondicherry": "34",
    "newdelhi": "07",
    "jk": "01",
    "jammukashmir": "01",
    "uttaranchal": "05",
    "tamilnadu": "33",
}


def state_code_from_text(text: str | None) -> str | None:
    """Parse a place-of-supply string such as '29-Karnataka', 'Karnataka (29)' or '29'."""
    if not text:
        return None
    m = re.search(r"\b(\d{2})\b", text)
    if m and m.group(1) in STATE_CODES:
        return m.group(1)
    key = re.sub(r"[^a-z]", "", text.lower().replace("&", "and"))
    return _NAME_TO_CODE.get(key) or _ALIASES.get(key)
