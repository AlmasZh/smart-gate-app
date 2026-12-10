"""Kazakhstan license plate validation, normalization, and region resolution."""

import re
from dataclasses import dataclass
from typing import Optional

KZ_REGIONS_2012: dict[str, str] = {
    "01": "Astana",
    "02": "Almaty",
    "03": "Akmola Region (Kokshetau)",
    "04": "Aktobe Region",
    "05": "Almaty Region (Qonaev)",
    "06": "Atyrau Region",
    "07": "West Kazakhstan Region (Oral)",
    "08": "Zhambyl Region (Taraz)",
    "09": "Karaganda Region",
    "10": "Kostanay Region",
    "11": "Kyzylorda Region",
    "12": "Mangystau Region (Aktau)",
    "13": "Turkestan Region",
    "14": "Pavlodar Region",
    "15": "North Kazakhstan Region (Petropavl)",
    "16": "East Kazakhstan Region (Oskemen)",
    "17": "Shymkent",
    "18": "Abai Region (Semey)",
    "19": "Zhetysu Region (Taldykorgan)",
    "20": "Ulytau Region (Zhezkazgan)",
}

KZ_REGIONS_PRE2012: dict[str, str] = {
    "A": "Almaty",
    "B": "Almaty Region",
    "C": "Akmola Region",
    "D": "Aktobe Region",
    "E": "Atyrau Region",
    "F": "East Kazakhstan Region",
    "H": "Zhambyl Region",
    "M": "Karaganda Region",
    "N": "Kyzylorda Region",
    "P": "North Kazakhstan Region",
    "R": "Mangystau Region",
    "S": "Pavlodar Region",
    "T": "North Kazakhstan (former)",
    "U": "East Kazakhstan (former)",
    "V": "Almaty Region (former)",
    "W": "Akmola Region (former)",
    "X": "South Kazakhstan / Turkestan",
    "Z": "Astana",
}


@dataclass
class ParsedKZPlate:
    normalized: str
    plate_format: str
    region_code: Optional[str]
    region_name: Optional[str]


def parse_kz_plate(raw_plate: str) -> ParsedKZPlate:
    """Validate and normalize a Kazakhstani license plate string.

    Raises ValueError if the input does not match a recognized Kazakhstan format.
    """
    compact = re.sub(r"[^A-Za-z0-9]", "", raw_plate or "").upper()
    if not compact:
        raise ValueError("License plate cannot be empty.")

    # 1. Modern 2012+ standard private vehicle: 3 digits + 3 letters + 2 digits (e.g. 123 ABC 02)
    m = re.fullmatch(r"(\d{3})([A-Z]{3})(\d{2})", compact)
    if m:
        digits, letters, reg = m.groups()
        if reg not in KZ_REGIONS_2012:
            raise ValueError(f"Unknown Kazakhstan region code '{reg}'. Valid codes are 01–20.")
        return ParsedKZPlate(
            normalized=f"{digits} {letters} {reg}",
            plate_format="2012_standard",
            region_code=reg,
            region_name=KZ_REGIONS_2012[reg],
        )

    # 2. Modern 2012+ corporate / legal entity: 3 digits + 2 letters + 2 digits (e.g. 123 AB 02)
    m = re.fullmatch(r"(\d{3})([A-Z]{2})(\d{2})", compact)
    if m:
        digits, letters, reg = m.groups()
        if reg not in KZ_REGIONS_2012:
            raise ValueError(f"Unknown Kazakhstan region code '{reg}'. Valid codes are 01–20.")
        return ParsedKZPlate(
            normalized=f"{digits} {letters} {reg}",
            plate_format="2012_corporate",
            region_code=reg,
            region_name=KZ_REGIONS_2012[reg],
        )

    # 3. Pre-2012 private: 1 letter + 3 digits + 3 letters (e.g. A 553 ZYM)
    m = re.fullmatch(r"([A-Z])(\d{3})([A-Z]{3})", compact)
    if m:
        reg_letter, digits, letters = m.groups()
        if reg_letter not in KZ_REGIONS_PRE2012:
            raise ValueError(f"Unknown pre-2012 region prefix '{reg_letter}'.")
        return ParsedKZPlate(
            normalized=f"{reg_letter} {digits} {letters}",
            plate_format="pre2012_standard",
            region_code=reg_letter,
            region_name=KZ_REGIONS_PRE2012[reg_letter],
        )

    # 4. Pre-2012 corporate: 1 letter + 3 digits + 2 letters (e.g. A 204 AK)
    m = re.fullmatch(r"([A-Z])(\d{3})([A-Z]{2})", compact)
    if m:
        reg_letter, digits, letters = m.groups()
        if reg_letter not in KZ_REGIONS_PRE2012:
            raise ValueError(f"Unknown pre-2012 region prefix '{reg_letter}'.")
        return ParsedKZPlate(
            normalized=f"{reg_letter} {digits} {letters}",
            plate_format="pre2012_corporate",
            region_code=reg_letter,
            region_name=KZ_REGIONS_PRE2012[reg_letter],
        )

    # 5. Special series (Diplomatic D 001618, Foreign H 783497, Police E 146 KP, Trailer 2573 AD, Transit 110391 AN, AST 455 AST)
    if re.fullmatch(r"[DH]\d{6}", compact):
        return ParsedKZPlate(
            normalized=f"{compact[0]} {compact[1:]}",
            plate_format="special",
            region_code=compact[0],
            region_name="Diplomatic / Foreign Series",
        )
    if re.fullmatch(r"E\d{3}[A-Z]{2}", compact):
        return ParsedKZPlate(
            normalized=f"{compact[0]} {compact[1:4]} {compact[4:]}",
            plate_format="special",
            region_code="E",
            region_name="Police / Special Service",
        )
    if re.fullmatch(r"\d{4}[A-Z]{2}", compact):
        return ParsedKZPlate(
            normalized=f"{compact[:4]} {compact[4:]}",
            plate_format="special",
            region_code=None,
            region_name="Trailer Plate",
        )
    if re.fullmatch(r"\d{6}[A-Z]{2}", compact):
        return ParsedKZPlate(
            normalized=f"{compact[:6]} {compact[6:]}",
            plate_format="special",
            region_code=None,
            region_name="Transit Plate",
        )
    if re.fullmatch(r"\d{3}AST", compact):
        return ParsedKZPlate(
            normalized=f"{compact[:3]} AST",
            plate_format="special",
            region_code="01",
            region_name="Astana (Special AST)",
        )

    raise ValueError(
        "Invalid Kazakhstan plate format. Examples: '123 ABC 02' (standard), "
        "'123 AB 02' (corporate), or 'A 553 ZYM' (pre-2012)."
    )
