"""Fictional suppliers, buyer and product catalogue for synthetic invoices.

All GSTINs are built from synthetic PANs that start with the reserved marker
``ZZ`` (see `SYNTHETIC_PAN_PREFIX`), carry a correct check digit, and are not
meant to belong to anyone. Company names are assembled from generic word lists.

The catalogue's HSN/SAC codes and GST rates are illustrative only, not a tax
reference.
"""

from __future__ import annotations

import random
import string
from dataclasses import dataclass, field
from decimal import Decimal

from gst_recon.validate.gstin import make_gstin
from gst_recon.validate.states import STATE_CODES

SYNTHETIC_PAN_PREFIX = "ZZ"

# States used for synthetic suppliers (a spread of large GST states).
SUPPLIER_STATES = ["29", "27", "33", "07", "24", "36", "19", "09", "32", "06", "08", "37"]

_NAME_A = [
    "Lotus",
    "Sapphire",
    "Indus",
    "Ganga",
    "Nimbus",
    "Banyan",
    "Saffron",
    "Peacock",
    "Kaveri",
    "Monsoon",
    "Deccan",
    "Himalaya",
    "Coral",
    "Vista",
    "Orbit",
    "Tulsi",
    "Aravalli",
    "Konark",
    "Narmada",
    "Shakti",
]
_NAME_B = [
    "Polymers",
    "Traders",
    "Packaging",
    "Electricals",
    "Agro Foods",
    "Hardware",
    "Stationers",
    "Logistics",
    "Textiles",
    "Chemicals",
    "Infotech",
    "Steel Works",
    "Distributors",
    "Enterprises",
    "Industries",
    "Paper Mills",
    "Pharma",
    "Tools",
]
_SUFFIX = ["Pvt Ltd", "LLP", "& Co", "Pvt. Ltd.", "Private Limited", "", "Enterprises"]
_STREETS = [
    "MG Road",
    "Station Road",
    "Industrial Area Phase II",
    "Ring Road",
    "Market Yard",
    "SIDCO Estate",
    "Gandhi Nagar",
    "Nehru Street",
    "Old Bypass",
    "KIADB Layout",
]


@dataclass(frozen=True)
class Product:
    description: str
    hsn_sac: str
    gst_rate: Decimal
    unit_price_range: tuple[int, int]
    cess_rate: Decimal = Decimal("0")
    unit: str = "Nos"


CATALOGUE: tuple[Product, ...] = (
    Product("Corrugated cartons 5-ply", "4819", Decimal("18"), (12, 90)),
    Product("LDPE packing film roll", "3920", Decimal("18"), (450, 2200), unit="Kg"),
    Product("Copier paper A4 75 GSM", "4802", Decimal("12"), (180, 320), unit="Ream"),
    Product("Laptop 14 inch i5", "8471", Decimal("18"), (38000, 72000)),
    Product("LED tube light 20W", "9405", Decimal("12"), (140, 420)),
    Product("Basmati rice 25 kg bag", "1006", Decimal("5"), (1400, 2600), unit="Bag"),
    Product("Steel fasteners assorted", "7318", Decimal("18"), (60, 900), unit="Box"),
    Product("Copper wire 2.5 sq mm", "8544", Decimal("18"), (1500, 4200), unit="Coil"),
    Product("Cotton fabric (metre)", "5208", Decimal("5"), (90, 380), unit="Mtr"),
    Product("Office chair ergonomic", "9401", Decimal("18"), (3200, 11000)),
    Product("Printer toner cartridge", "8443", Decimal("18"), (900, 4800)),
    Product(
        "Aerated soft drink crate",
        "2202",
        Decimal("28"),
        (480, 900),
        cess_rate=Decimal("12"),
        unit="Crate",
    ),
    Product("Freight charges (road)", "9965", Decimal("5"), (1200, 18000), unit="Trip"),
    Product("Annual maintenance service", "9987", Decimal("18"), (2500, 30000), unit="Job"),
    Product("Professional consulting fee", "9983", Decimal("18"), (5000, 60000), unit="Job"),
    Product("Industrial solvent drum", "3814", Decimal("18"), (2800, 9500), unit="Drum"),
)


@dataclass
class Party:
    name: str
    gstin: str
    address: str
    state_code: str
    phone: str
    email: str
    # Other registrations of the same PAN in other states (for wrong-GSTIN cases).
    other_gstins: list[str] = field(default_factory=list)
    invoice_style: int = 0
    invoice_prefix: str = ""

    @property
    def state_name(self) -> str:
        return STATE_CODES[self.state_code]


def synthetic_pan(rng: random.Random, holder_type: str = "C") -> str:
    """A PAN-shaped string starting with the synthetic marker 'ZZ'."""
    letters = string.ascii_uppercase
    return (
        SYNTHETIC_PAN_PREFIX
        + rng.choice(letters)
        + holder_type
        + rng.choice(letters)
        + f"{rng.randrange(10000):04d}"
        + rng.choice(letters)
    )


def _company_name(rng: random.Random, used: set[str]) -> str:
    while True:
        name = f"{rng.choice(_NAME_A)} {rng.choice(_NAME_B)} {rng.choice(_SUFFIX)}".strip()
        if name not in used:
            used.add(name)
            return name


def _address(rng: random.Random, state_code: str) -> str:
    return (
        f"{rng.randint(1, 450)}, {rng.choice(_STREETS)}, "
        f"{STATE_CODES[state_code]} - {rng.randint(110001, 855999)}"
    )


def make_party(rng: random.Random, state_code: str, used: set[str]) -> Party:
    holder = rng.choice("CCCFP")  # mostly companies, some firms and proprietors
    pan = synthetic_pan(rng, holder)
    name = _company_name(rng, used)
    others = [s for s in SUPPLIER_STATES if s != state_code]
    other_states = rng.sample(others, k=2)
    slug = "".join(w[0] for w in name.split()[:3]).upper()
    return Party(
        name=name,
        gstin=make_gstin(state_code, pan, "1"),
        address=_address(rng, state_code),
        state_code=state_code,
        phone=f"+91 {rng.randint(70000, 99999)} {rng.randint(10000, 99999)}",
        email=f"accounts@{slug.lower()}-example.invalid",
        other_gstins=[make_gstin(s, pan, "1") for s in other_states],
        invoice_style=rng.randrange(5),
        invoice_prefix=slug or "INV",
    )


def make_suppliers(rng: random.Random, n: int, buyer_state: str) -> list[Party]:
    """About half the suppliers sit in the buyer's state (intra-state supplies)."""
    used: set[str] = set()
    parties = []
    for i in range(n):
        state = (
            buyer_state
            if i % 2 == 0
            else rng.choice([s for s in SUPPLIER_STATES if s != buyer_state])
        )
        parties.append(make_party(rng, state, used))
    return parties


def make_buyer(rng: random.Random, state_code: str) -> Party:
    return make_party(rng, state_code, {"__buyer__"})
