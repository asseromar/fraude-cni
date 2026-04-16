"""
mrz_fraud_detector.py
----------------------
Detects MRZ (Machine Readable Zone) fraud in French CNI (Carte Nationale d'Identité).

Supports:
- New CNI (post-2021): TD1 format, 3 lines × 30 characters, MRZ on recto
- Old CNI (pre-2021): TD3 format, 2 lines × 44 characters, MRZ on verso (often vertical)

Input:  PDF (any page) or image (JPG, PNG, BMP, TIFF)
Output: MRZResult dataclass with score, label, checksum details, parsed fields

Fraud signals:
- Any failed ICAO checksum → tampered field
- Impossible dates (future birth date, expired > 10 years)
- Malformed line lengths
- Unreadable / missing MRZ zone

Labels:
- VALID        (score 0)   — all checksums pass, no anomalies
- SUSPICIOUS   (score 3)   — 1 checksum fails (could be OCR noise)
- HIGH_RISK    (score 7)   — 2+ checksums fail
- INCONCLUSIVE (score -1)  — MRZ not found or unreadable

Dependencies: pymupdf, opencv-python, pytesseract, Pillow
"""

import re
import sys
import argparse
import logging
from dataclasses import dataclass, field
from datetime import datetime, date
from pathlib import Path
from typing import Optional

import cv2
import fitz  # PyMuPDF
import numpy as np
import pytesseract
from PIL import Image

# ─────────────────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("mrz_detector")


# ─────────────────────────────────────────────────────────────────────────────
# DATA STRUCTURES
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ChecksumResult:
    field_name: str
    raw_field: str
    check_digit: str
    computed: str
    passed: bool
    uncertain: bool = False  # True when check digit falls in a padded/truncated zone

    def __str__(self):
        if self.uncertain:
            status = "?"
        else:
            status = "✓" if self.passed else "✗"
        suffix = " (truncated — unreliable)" if self.uncertain else ""
        return f"  [{status}] {self.field_name}: expected={self.check_digit} computed={self.computed}{suffix}"


@dataclass
class ParsedMRZ:
    format: str                         # "TD1" or "TD3"
    raw_lines: list[str]
    repaired_lines: list[str]
    document_type: str = ""
    country: str = ""
    document_number: str = ""
    birth_date: str = ""
    sex: str = ""
    expiry_date: str = ""
    nationality: str = ""
    surname: str = ""
    given_names: str = ""
    optional1: str = ""
    optional2: str = ""


@dataclass
class MRZResult:
    label: str                          # VALID / SUSPICIOUS / HIGH_RISK / INCONCLUSIVE
    score: int                          # 0, 3, 7, or -1
    mrz_format: str                     # TD1, TD3, or UNKNOWN
    checksums: list[ChecksumResult] = field(default_factory=list)
    parsed: Optional[ParsedMRZ] = None
    anomalies: list[str] = field(default_factory=list)
    raw_mrz: str = ""
    repaired_mrz: str = ""
    debug_info: dict = field(default_factory=dict)


# ─────────────────────────────────────────────────────────────────────────────
# ICAO MRZ CHECKSUM
# ─────────────────────────────────────────────────────────────────────────────

_CHAR_VALUES = {c: i for i, c in enumerate("0123456789")}
_CHAR_VALUES.update({c: i + 10 for i, c in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ")})
_CHAR_VALUES["<"] = 0
_WEIGHTS = [7, 3, 1]


def icao_checksum(data: str) -> str:
    """Compute ICAO 9303 checksum digit for a field string."""
    total = 0
    for i, ch in enumerate(data):
        val = _CHAR_VALUES.get(ch.upper(), 0)
        total += val * _WEIGHTS[i % 3]
    return str(total % 10)


def verify_checksum(
    field_name: str,
    data: str,
    expected_digit: str,
    check_digit_ocr_pos: int = -1,
    ocr_lengths: list[int] = None,
    line_idx: int = 0,
) -> ChecksumResult:
    """
    Compute and verify an ICAO checksum.

    check_digit_ocr_pos: absolute position of the check digit character in
                         the MRZ line (0-indexed). Used to detect truncation.
    ocr_lengths:         actual OCR output lengths before padding, per line.
    line_idx:            which MRZ line (0-based) the check digit is on.
    """
    computed = icao_checksum(data)
    # Detect if the check digit position was actually OCR'd or is padding
    uncertain = False
    if ocr_lengths and line_idx < len(ocr_lengths) and check_digit_ocr_pos >= 0:
        if check_digit_ocr_pos >= ocr_lengths[line_idx]:
            uncertain = True  # check digit was beyond what OCR read → it's padding '<'
    return ChecksumResult(
        field_name=field_name,
        raw_field=data,
        check_digit=expected_digit,
        computed=computed,
        passed=(computed == expected_digit),
        uncertain=uncertain,
    )


# ─────────────────────────────────────────────────────────────────────────────
# OCR REPAIR LAYER — positional character confusion fixes
# ─────────────────────────────────────────────────────────────────────────────

def _alpha_only(s: str) -> str:
    """Replace digit-like characters in an alphabetic field."""
    return s.replace("0", "O").replace("1", "I").replace("8", "B").replace("5", "S")


def _digit_only(s: str) -> str:
    """Replace letter-like characters in a numeric field."""
    return s.replace("O", "0").replace("I", "1").replace("B", "8").replace("S", "5").replace("Z", "2")


def _correct_doc_number(field: str, check_digit: str) -> str:
    """
    Attempt to auto-correct a doc_number field that fails its checksum.
    Tries two operations in order:
      1. Single-char substitution (O↔0, I↔1, B↔8, S↔5)
      2. Single-char deletion + right-pad with '<' (fixes OCR insertion errors)
    Returns the corrected field if exactly one correction produces the right
    checksum, otherwise returns the original field unchanged.
    """
    if icao_checksum(field) == check_digit:
        return field  # already correct

    subs = {"O": ["0", "<"], "0": ["O"], "I": ["1"], "1": ["I"],
            "B": ["8"], "8": ["B"], "S": ["5"], "5": ["S"]}
    n = len(field)
    candidates = []

    # Pass 1 — single substitution
    for i, ch in enumerate(field):
        for repl in subs.get(ch, []):
            cand = field[:i] + repl + field[i + 1:]
            if icao_checksum(cand) == check_digit:
                candidates.append(cand)

    # Pass 2 — single deletion + pad (handles OCR character insertion)
    if not candidates:
        for i in range(n):
            cand = field[:i] + field[i + 1:] + "<"
            if len(cand) == n and icao_checksum(cand) == check_digit:
                candidates.append(cand)

    unique = list(dict.fromkeys(candidates))
    if len(unique) == 1:
        log.debug(f"doc_number auto-corrected: '{field}' → '{unique[0]}'")
        return unique[0]

    # Ambiguous or no fix found — return original and let checksum flag it
    return field


def repair_td1(lines: list[str]) -> list[str]:
    """Apply positional repair rules for TD1 (3 × 30) format."""
    if len(lines) != 3 or any(len(l) != 30 for l in lines):
        return lines  # can't repair without correct structure

    l1, l2, l3 = lines[0], lines[1], lines[2]

    # Line 1: cols 0-1=doc_type (alpha), 2-4=country (alpha), 5-14=doc_number, 15=check, 16-29=optional1
    l1 = list(l1)
    l1[0:5] = list(_alpha_only(l1[0] + l1[1] + l1[2] + l1[3] + l1[4]))
    l1[15] = _digit_only(l1[15])
    l1 = "".join(l1)

    # Auto-correct doc_number using its check digit as oracle.
    # Do this BEFORE any further repair on L1[5:14] to avoid breaking a
    # correction that already produces the right checksum.
    doc_num   = l1[5:14]
    doc_check = l1[14]
    doc_num   = _correct_doc_number(doc_num, doc_check)
    l1 = l1[:5] + doc_num + l1[14:]

    # Line 2: cols 0-5=birth_date, 6=check, 7=sex, 8-13=expiry, 14=check, 15-29=optional+composite_check
    l2 = list(l2)
    for i in [0, 1, 2, 3, 4, 5]:    # birth date — digits
        l2[i] = _digit_only(l2[i])
    l2[6] = _digit_only(l2[6])       # birth check
    l2[7] = _alpha_only(l2[7])       # sex (M/F/<)
    for i in [8, 9, 10, 11, 12, 13]: # expiry date — digits
        l2[i] = _digit_only(l2[i])
    l2[14] = _digit_only(l2[14])     # expiry check
    l2[29] = _digit_only(l2[29])     # composite check
    l2 = "".join(l2)

    # Line 3: surname<<given (all alpha + filler <)
    l3 = _alpha_only(l3)

    return [l1, l2, l3]


def repair_td3(lines: list[str]) -> list[str]:
    """Apply positional repair rules for TD3 (2 × 44) format."""
    if len(lines) != 2 or any(len(l) != 44 for l in lines):
        return lines

    l1, l2 = lines[0], lines[1]

    # Line 1: 0-1=doc_type, 2-4=country, 5-43=surname<<given (all alpha)
    l1 = list(l1)
    l1[0:5] = list(_alpha_only("".join(l1[0:5])))
    l1[5:] = list(_alpha_only("".join(l1[5:])))
    l1 = "".join(l1)

    # Line 2: 0-8=doc_number, 9=check, 10-12=nationality, 13-18=birth_date,
    #          19=check, 20=sex, 21-26=expiry, 27=check, 28-41=optional, 42=check, 43=composite_check
    l2 = list(l2)
    for i in range(0, 9):  # doc number — alphanumeric, leave as-is
        pass
    l2[9] = _digit_only(l2[9])
    l2[10:13] = list(_alpha_only("".join(l2[10:13])))
    for i in range(13, 19):  # birth date
        l2[i] = _digit_only(l2[i])
    l2[19] = _digit_only(l2[19])
    l2[20] = _alpha_only(l2[20])  # sex
    for i in range(21, 27):  # expiry
        l2[i] = _digit_only(l2[i])
    l2[27] = _digit_only(l2[27])
    l2[42] = _digit_only(l2[42])
    l2[43] = _digit_only(l2[43])
    l2 = "".join(l2)

    return [l1, l2]


# ─────────────────────────────────────────────────────────────────────────────
# MRZ PARSING — field extraction by format
# ─────────────────────────────────────────────────────────────────────────────

def _split_name(name_field: str) -> tuple[str, str]:
    """Split 'SURNAME<<GIVEN<NAMES' into (surname, given_names)."""
    parts = name_field.split("<<", 1)
    surname = parts[0].replace("<", " ").strip()
    given = parts[1].replace("<", " ").strip() if len(parts) > 1 else ""
    return surname, given


def parse_td1(lines: list[str]) -> ParsedMRZ:
    l1, l2, l3 = lines
    surname, given = _split_name(l3)
    return ParsedMRZ(
        format="TD1",
        raw_lines=lines,
        repaired_lines=lines,
        document_type=l1[0:2].strip("<"),
        country=l1[2:5],
        document_number=l1[5:14],
        optional1=l1[16:29],
        birth_date=l2[0:6],
        sex=l2[7],
        expiry_date=l2[8:14],
        nationality=l2[15:18],
        optional2=l2[18:29],
        surname=surname,
        given_names=given,
    )


def parse_td3(lines: list[str]) -> ParsedMRZ:
    l1, l2 = lines
    surname, given = _split_name(l1[5:44])
    return ParsedMRZ(
        format="TD3",
        raw_lines=lines,
        repaired_lines=lines,
        document_type=l1[0:2].strip("<"),
        country=l1[2:5],
        surname=surname,
        given_names=given,
        document_number=l2[0:9],
        nationality=l2[10:13],
        birth_date=l2[13:19],
        sex=l2[20],
        expiry_date=l2[21:27],
        optional1=l2[28:42],
    )


# ─────────────────────────────────────────────────────────────────────────────
# OLD FRENCH CNI NATIONAL VARIANT (pre-2021, TD3-based but non-standard layout)
#
# Old French CNI (issued ~1994–2021) uses a TD3 envelope but with a NATIONAL
# EXTENSION to line 2. The structure deviates from ICAO standard as follows:
#
# Line 1 (44 chars) — same as standard TD3:
#   [0:2]   document type ("ID")
#   [2:5]   country ("FRA")
#   [5:44]  SURNAME<<GIVEN<NAMES (filler "<")
#
# Line 2 (44 chars) — NATIONAL VARIANT:
#   [0:12]  12-digit national card number (e.g. "130342300747")
#   [12]    check digit for [0:12] card number
#   [13:20] first given name (7 chars, padded with "<")
#   [20:22] "<<" filler separator
#   [22:27] abbreviated second given name (5 chars)
#   [27:33] birth date YYMMDD
#   [33]    birth date check digit
#   [34]    sex (M / F / <)
#   [35:41] expiry date YYMMDD
#   [41]    expiry date check digit
#   [42:44] additional filler (often "<<" or "00")
#
# Key difference from standard TD3:
#   - Card number is 12 chars at [0:12] (standard uses 9-char doc number at [0:9])
#   - Given names appear in LINE 2 (standard puts them in line 1 only)
#   - Birth date is at [27:33] (standard: [13:19])
#   - Expiry is at [35:41] (standard: [21:27])
#   - NO composite check digit
# ─────────────────────────────────────────────────────────────────────────────

def _is_old_cni_format(l2: str) -> bool:
    """
    Detect whether TD3 line 2 is old French CNI national variant.
    Signals:
    - Positions [13:20] contain letters (given name) instead of all digits (birth date)
    - Positions [0:12] are all digits or OCR-of-digits (the 12-digit card number)
    - Character at [12] is a digit (check digit for card number)
    Returns True if old CNI format is likely.
    """
    if len(l2) < 30:
        return False
    # Standard TD3: l2[13:19] must be all digits (YYMMDD birth date)
    # Old CNI:      l2[13:19] contains letters (given name abbreviation)
    birth_zone = l2[13:19]
    has_letters_in_birth_zone = any(c.isalpha() for c in birth_zone)

    # Also check: l2[0:12] should look like a 12-digit number (possibly with OCR digit errors)
    card_num_zone = l2[0:12]
    looks_like_12digit = sum(1 for c in card_num_zone if c.isdigit()) >= 9

    return has_letters_in_birth_zone and looks_like_12digit


def parse_old_cni_td3(lines: list[str]) -> ParsedMRZ:
    """Parse old French CNI TD3 national variant line 2 layout."""
    l1, l2 = lines
    surname, given_from_l1 = _split_name(l1[5:44])

    # Line 2 fields (national variant layout)
    card_number  = l2[0:12]
    given_name_1 = l2[13:20].replace("<", " ").strip()
    given_name_2 = l2[22:27].replace("<", " ").strip()
    birth_date   = l2[27:33]
    sex          = l2[34] if len(l2) > 34 else "<"
    expiry_date  = l2[35:41] if len(l2) > 41 else l2[35:].ljust(6, "<")

    # Build given names: prefer line 2 given names (more specific); fall back to line 1
    given_combined = f"{given_name_1} {given_name_2}".strip()

    # Repair nationality: old CNI prints "FRA" but OCR often reads digits
    # We know it's always "FRA" for French nationals — hardcode as such
    # (checking line 1 country code "FRA" confirms nationality)
    nationality = "FRA" if l1[2:5].replace("4", "F").replace("7", "R").replace("0", "A") in ("FRA", "<<") else l1[2:5]

    return ParsedMRZ(
        format="TD3_OLD_CNI",
        raw_lines=lines,
        repaired_lines=lines,
        document_type=l1[0:2].strip("<"),
        country=l1[2:5],
        surname=surname,
        given_names=given_combined if given_combined else given_from_l1,
        document_number=card_number,
        nationality=nationality,
        birth_date=birth_date,
        sex=sex,
        expiry_date=expiry_date,
        optional1=l2[42:44] if len(l2) >= 44 else "",
    )


def validate_checksums_old_cni_td3(lines: list[str], ocr_lengths: list[int] = None) -> list[ChecksumResult]:
    """
    Validate checksums for old French CNI TD3 national variant.

    Verifiable checksums (using the revised field positions):
    1. card_number (l2[0:12]) → check at l2[12]
    2. birth_date  (l2[27:33]) → check at l2[33]
    3. expiry_date (l2[35:41]) → check at l2[41]  (often truncated in photos)
    NO composite check in this national variant.
    """
    l1, l2 = lines
    ol = ocr_lengths or [44, 44]
    results = []

    # 1. 12-digit card number + check at pos 12
    results.append(verify_checksum(
        "card_number", l2[0:12], l2[12],
        check_digit_ocr_pos=12, ocr_lengths=ol, line_idx=1,
    ))

    # 2. Birth date at [27:33] + check at [33]
    results.append(verify_checksum(
        "birth_date", l2[27:33], l2[33],
        check_digit_ocr_pos=33, ocr_lengths=ol, line_idx=1,
    ))

    # 3. Expiry date at [35:41] + check at [41]
    expiry_field = l2[35:41] if len(l2) > 41 else l2[35:].ljust(6, "<")
    expiry_check = l2[41] if len(l2) > 41 else "<"
    results.append(verify_checksum(
        "expiry_date", expiry_field, expiry_check,
        check_digit_ocr_pos=41, ocr_lengths=ol, line_idx=1,
    ))

    return results


# ─────────────────────────────────────────────────────────────────────────────
# CHECKSUM VALIDATION — format-specific
#
# ocr_lengths: list of the actual OCR line lengths BEFORE padding.
# Any check digit character that falls at or beyond ocr_lengths[line] is
# considered "uncertain" — it's a padding '<', not a real OCR read.
# ─────────────────────────────────────────────────────────────────────────────

def validate_checksums_td1(lines: list[str], ocr_lengths: list[int] = None) -> list[ChecksumResult]:
    l1, l2, _ = lines
    ol = ocr_lengths or [30, 30, 30]
    results = []

    # 1. Document number (l1[5:14]) + check at l1[14]
    results.append(verify_checksum("document_number", l1[5:14], l1[14],
                                   check_digit_ocr_pos=14, ocr_lengths=ol, line_idx=0))

    # 2. Birth date (l2[0:6]) + check at l2[6]
    results.append(verify_checksum("birth_date", l2[0:6], l2[6],
                                   check_digit_ocr_pos=6, ocr_lengths=ol, line_idx=1))

    # 3. Expiry date (l2[8:14]) + check at l2[14]
    results.append(verify_checksum("expiry_date", l2[8:14], l2[14],
                                   check_digit_ocr_pos=14, ocr_lengths=ol, line_idx=1))

    # 4. Composite: l1[5:30] + l2[0:7] + l2[8:15] + l2[18:29], check at l2[29]
    composite = l1[5:30] + l2[0:7] + l2[8:15] + l2[18:29]
    results.append(verify_checksum("composite", composite, l2[29],
                                   check_digit_ocr_pos=29, ocr_lengths=ol, line_idx=1))

    return results


def validate_checksums_td3(lines: list[str], ocr_lengths: list[int] = None) -> list[ChecksumResult]:
    l1, l2 = lines
    ol = ocr_lengths or [44, 44]
    results = []

    # 1. Document number (l2[0:9]) + check at l2[9]
    results.append(verify_checksum("document_number", l2[0:9], l2[9],
                                   check_digit_ocr_pos=9, ocr_lengths=ol, line_idx=1))

    # 2. Birth date (l2[13:19]) + check at l2[19]
    results.append(verify_checksum("birth_date", l2[13:19], l2[19],
                                   check_digit_ocr_pos=19, ocr_lengths=ol, line_idx=1))

    # 3. Expiry date (l2[21:27]) + check at l2[27]
    results.append(verify_checksum("expiry_date", l2[21:27], l2[27],
                                   check_digit_ocr_pos=27, ocr_lengths=ol, line_idx=1))

    # 4. Optional field (l2[28:42]) + check at l2[42]
    results.append(verify_checksum("optional", l2[28:42], l2[42],
                                   check_digit_ocr_pos=42, ocr_lengths=ol, line_idx=1))

    # 5. Composite: l2[0:10] + l2[13:20] + l2[21:43], check at l2[43]
    composite = l2[0:10] + l2[13:20] + l2[21:43]
    results.append(verify_checksum("composite", composite, l2[43],
                                   check_digit_ocr_pos=43, ocr_lengths=ol, line_idx=1))

    return results


def validate_checksums_td3(lines: list[str], ocr_lengths: list[int] = None) -> list[ChecksumResult]:
    l1, l2 = lines
    ol = ocr_lengths or [44, 44]
    results = []

    # 1. Document number (l2[0:9]) + check at l2[9]
    results.append(verify_checksum("document_number", l2[0:9], l2[9],
                                   check_digit_ocr_pos=9, ocr_lengths=ol, line_idx=1))

    # 2. Birth date (l2[13:19]) + check at l2[19]
    results.append(verify_checksum("birth_date", l2[13:19], l2[19],
                                   check_digit_ocr_pos=19, ocr_lengths=ol, line_idx=1))

    # 3. Expiry date (l2[21:27]) + check at l2[27]
    results.append(verify_checksum("expiry_date", l2[21:27], l2[27],
                                   check_digit_ocr_pos=27, ocr_lengths=ol, line_idx=1))

    # 4. Optional field (l2[28:42]) + check at l2[42]
    results.append(verify_checksum("optional", l2[28:42], l2[42],
                                   check_digit_ocr_pos=42, ocr_lengths=ol, line_idx=1))

    # 5. Composite: l2[0:10] + l2[13:20] + l2[21:43], check at l2[43]
    composite = l2[0:10] + l2[13:20] + l2[21:43]
    results.append(verify_checksum("composite", composite, l2[43],
                                   check_digit_ocr_pos=43, ocr_lengths=ol, line_idx=1))

    return results


# ─────────────────────────────────────────────────────────────────────────────
# DATE ANOMALY DETECTION
# ─────────────────────────────────────────────────────────────────────────────

def _parse_mrz_date(date_str: str, field: str) -> tuple[Optional[date], Optional[str]]:
    """Parse YYMMDD date string. Returns (date, anomaly_message) or (None, error)."""
    try:
        yy, mm, dd = int(date_str[0:2]), int(date_str[2:4]), int(date_str[4:6])
        today = datetime.today()

        if field == "birth_date":
            # Two-digit year: >current year → previous century (person born in 1900s)
            year = 1900 + yy if yy > today.year % 100 else 2000 + yy
        else:  # expiry_date
            year = 2000 + yy  # expiry dates are always in the future from issue

        return date(year, mm, dd), None
    except (ValueError, IndexError) as e:
        return None, f"Unparseable {field}: '{date_str}' — {e}"


def check_date_anomalies(parsed: ParsedMRZ, checksums: list = None) -> list[str]:
    """
    Check for impossible or suspicious dates in the parsed MRZ.
    If a checksum for a date field is marked 'uncertain' (truncated scan),
    we skip the parse-error anomaly for that field — it's not real data.
    """
    # Build a set of field names whose check digits were uncertain (truncated zone)
    uncertain_fields = set()
    if checksums:
        for cs in checksums:
            if cs.uncertain:
                uncertain_fields.add(cs.field_name)

    anomalies = []
    today = datetime.today().date()

    birth, err = _parse_mrz_date(parsed.birth_date, "birth_date")
    if err:
        if "birth_date" not in uncertain_fields:
            anomalies.append(err)
        else:
            log.debug(f"Skipping birth_date parse error (truncated field): {err}")
    elif birth:
        if birth > today:
            anomalies.append(f"Birth date {parsed.birth_date} is in the future")
        age = (today - birth).days / 365.25
        if age > 120:
            anomalies.append(f"Birth date implies impossible age: {age:.0f} years")

    expiry, err = _parse_mrz_date(parsed.expiry_date, "expiry_date")
    if err:
        if "expiry_date" not in uncertain_fields:
            anomalies.append(err)
        else:
            log.debug(f"Skipping expiry_date parse error (truncated field): {err}")
    elif expiry:
        years_expired = (today - expiry).days / 365.25
        if years_expired > 10:
            anomalies.append(f"Document expired {years_expired:.1f} years ago (>{10}y threshold)")

    return anomalies


# ─────────────────────────────────────────────────────────────────────────────
# SCORING
# ─────────────────────────────────────────────────────────────────────────────

def compute_score(checksums: list[ChecksumResult], anomalies: list[str]) -> tuple[int, str]:
    """
    Score the MRZ result.
    Uncertain checksums (check digit was in a truncated/padded zone) are
    excluded from the failure count — we can't penalize for data we never had.

    Scoring logic:
      - 0 definite failures, 0 anomalies → VALID
        (uncertain checksums don't affect VALID — they mean "can't verify", not "wrong")
      - 1 definite failure, 0 anomalies → SUSPICIOUS (could be OCR noise)
      - 2+ definite failures OR any anomaly → HIGH_RISK
    """
    definite_failures = sum(1 for c in checksums if not c.passed and not c.uncertain)
    anomalies_count   = len(anomalies)

    if definite_failures == 0 and anomalies_count == 0:
        return 0, "VALID"
    elif definite_failures == 1 and anomalies_count == 0:
        return 3, "SUSPICIOUS"
    else:
        return 7, "HIGH_RISK"


# ─────────────────────────────────────────────────────────────────────────────
# IMAGE PROCESSING — CARD-FIRST, THEN MRZ DETECTION
#
# Strategy overview:
#   Real CNI scans are photos of a card lying on a surface, placed inside an
#   A4 PDF page. The card is small relative to the page, often tilted, and
#   sometimes photographed vertically. We cannot assume the MRZ fills the full
#   page width — we must find the card first, deskew it, then find the MRZ
#   within that card.
#
#   Step A: isolate the card rectangle (largest non-white quad in the page)
#   Step B: deskew the card to a normalized upright rectangle
#   Step C: try all 4 orientations of the deskewed card (0°, 90°, 180°, 270°)
#   Step D: on each orientation, look for the MRZ strip in the bottom ~30%
#   Step E: OCR the best candidate strip
# ─────────────────────────────────────────────────────────────────────────────

def pdf_to_images(pdf_path: Path, dpi: int = 300) -> list[np.ndarray]:
    """Rasterize all PDF pages to numpy BGR arrays at given DPI."""
    doc = fitz.open(str(pdf_path))
    images = []
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)
    for page in doc:
        pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
        images.append(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
    doc.close()
    log.info(f"PDF rasterized: {len(images)} page(s) at {dpi} DPI")
    return images


def load_image(image_path: Path) -> list[np.ndarray]:
    """Load a single image file as a BGR numpy array."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")
    return [img]


# ── Step A: find the card rectangle ──────────────────────────────────────────

def find_card_contour(img: np.ndarray) -> Optional[np.ndarray]:
    """
    Find the CNI card as the largest quadrilateral contour in the page.
    Returns a 4-point contour (shape: 4×1×2) or None.

    Handles two common scan types:
    - Card on dark/patterned background: Canny edges on the card boundary
    - Card on white/light background (scanner output): detect non-white region
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    page_area = h * w

    # ── Strategy 1: Canny edge detection (works on dark/patterned backgrounds) ──
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 30, 100)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edges_dilated = cv2.dilate(edges, kernel, iterations=2)
    quad = _find_best_quad(edges_dilated, page_area, min_area_ratio=0.05)
    if quad is not None:
        log.debug("Card found via Canny edge detection")
        return quad

    # ── Strategy 2: Non-white region detection (works on white scanner backgrounds) ──
    # Threshold: pixels significantly darker than white are "card"
    _, non_white = cv2.threshold(gray, 230, 255, cv2.THRESH_BINARY_INV)
    # Close small gaps (text, watermarks, shadows on the card surface)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    non_white = cv2.morphologyEx(non_white, cv2.MORPH_CLOSE, kernel_close)
    non_white = cv2.morphologyEx(non_white, cv2.MORPH_DILATE, kernel_close)
    quad = _find_best_quad(non_white, page_area, min_area_ratio=0.03)
    if quad is not None:
        log.debug("Card found via non-white region detection")
        return quad

    # ── Strategy 3: Otsu binarization (handles uneven lighting) ──
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel_close2 = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 20))
    otsu = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, kernel_close2)
    quad = _find_best_quad(otsu, page_area, min_area_ratio=0.03)
    if quad is not None:
        log.debug("Card found via Otsu binarization")
        return quad

    log.debug("Card contour not found with any strategy")
    return None


def _find_best_quad(binary: np.ndarray, page_area: int, min_area_ratio: float = 0.05) -> Optional[np.ndarray]:
    """
    Find the largest quad contour in a binary image that covers at least min_area_ratio of the page.
    """
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for cnt in contours[:8]:
        area = cv2.contourArea(cnt)
        if area < page_area * min_area_ratio:
            break

        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)

        if len(approx) == 4:
            log.debug(f"Quad found: area={area:.0f} ({100*area/page_area:.1f}% of page), 4 vertices")
            return approx

        # Try with more relaxed epsilon if 4-point fails
        approx2 = cv2.approxPolyDP(cnt, 0.05 * peri, True)
        if len(approx2) == 4:
            log.debug(f"Quad found (relaxed): area={area:.0f}")
            return approx2

    # Fallback: bounding rect of largest contour
    cnt = contours[0]
    area = cv2.contourArea(cnt)
    if area > page_area * min_area_ratio:
        x, y, cw, ch = cv2.boundingRect(cnt)
        log.debug(f"Quad: using bounding rect fallback, area={area:.0f}")
        return np.array([[[x, y]], [[x+cw, y]], [[x+cw, y+ch]], [[x, y+ch]]], dtype=np.int32)

    return None


# ── Step B: deskew the card ───────────────────────────────────────────────────

def deskew_card(img: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """
    Perspective-correct the card using the 4-point quad.
    Returns a rectified BGR image of the card.
    The output is always landscape-oriented (width ≥ height).
    """
    pts = quad.reshape(4, 2).astype(np.float32)

    # Order points: top-left, top-right, bottom-right, bottom-left
    rect = _order_points(pts)
    tl, tr, br, bl = rect

    # Target dimensions
    width_top = np.linalg.norm(tr - tl)
    width_bot = np.linalg.norm(br - bl)
    dst_w = int(max(width_top, width_bot))

    height_left = np.linalg.norm(bl - tl)
    height_right = np.linalg.norm(br - tr)
    dst_h = int(max(height_left, height_right))

    dst_pts = np.array([
        [0, 0],
        [dst_w - 1, 0],
        [dst_w - 1, dst_h - 1],
        [0, dst_h - 1],
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(rect, dst_pts)
    warped = cv2.warpPerspective(img, M, (dst_w, dst_h))

    # Ensure landscape orientation
    if warped.shape[0] > warped.shape[1]:
        warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)

    log.debug(f"Card deskewed to {warped.shape[1]}×{warped.shape[0]} px")
    return warped


def _order_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as [top-left, top-right, bottom-right, bottom-left]."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]   # TL: smallest sum
    rect[2] = pts[np.argmax(s)]   # BR: largest sum
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # TR: smallest diff
    rect[3] = pts[np.argmax(diff)]  # BL: largest diff
    return rect


# ── Step C+D: find MRZ within the card ───────────────────────────────────────

def detect_mrz_in_card(card: np.ndarray, debug: bool = False, debug_prefix: str = "") -> Optional[np.ndarray]:
    """
    Try all 4 orientations of the card and extract the MRZ strip from each.
    Returns the best MRZ crop (the one that produces the longest clean OCR line),
    or None if nothing plausible is found.

    MRZ position heuristic:
    - On a landscape card: MRZ is in the bottom 30% of the card height
    - TD1 (new CNI): 3 lines in the bottom strip
    - TD3 (old CNI): 2 lines in the bottom strip (or full-height if vertical)
    """
    rotations = [
        ("0°",   card),
        ("90°",  cv2.rotate(card, cv2.ROTATE_90_CLOCKWISE)),
        ("180°", cv2.rotate(card, cv2.ROTATE_180)),
        ("270°", cv2.rotate(card, cv2.ROTATE_90_COUNTERCLOCKWISE)),
    ]

    best_crop = None
    best_score = 0
    best_label = ""

    for label, rot_card in rotations:
        # Only try landscape orientations (wider than tall)
        h, w = rot_card.shape[:2]
        if h > w * 1.2:
            continue  # skip portrait orientations — MRZ is always on landscape card

        crop = _extract_bottom_strip(rot_card)
        if crop is None:
            continue

        # Quick OCR to score this orientation
        score = _score_mrz_crop(crop)
        log.debug(f"Orientation {label}: MRZ score={score}")

        if score > best_score:
            best_score = score
            best_crop = crop
            best_label = label

    if best_crop is not None:
        log.info(f"Best card orientation: {best_label} (score={best_score})")
        if debug and debug_prefix:
            cv2.imwrite(f"{debug_prefix}_mrz_crop.png", best_crop)
            log.debug(f"MRZ crop saved to {debug_prefix}_mrz_crop.png")

    return best_crop if best_score > 0 else None


def _extract_bottom_strip(card: np.ndarray) -> Optional[np.ndarray]:
    """
    Extract the bottom 30% of the card as the MRZ candidate strip.
    Applies local binarization and morphological cleanup.
    """
    h, w = card.shape[:2]
    # MRZ is in the bottom 30% for both TD1 and TD3
    y_start = int(h * 0.65)
    strip = card[y_start:, :]

    if strip.shape[0] < 20:
        return None

    return strip


def _score_mrz_crop(crop: np.ndarray) -> int:
    """
    Score a candidate MRZ strip by quick-OCRing it and counting MRZ-valid
    characters and '<' fillers. Higher = more likely a real MRZ.
    Returns 0 if the strip looks like garbage.
    """
    # Downscale for fast scoring pass
    h, w = crop.shape[:2]
    if w > 1200:
        scale = 1200 / w
        crop = cv2.resize(crop, (1200, int(h * scale)), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    pil_img = Image.fromarray(gray)

    config = "--psm 6 --oem 1 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<"
    try:
        text = pytesseract.image_to_string(pil_img, config=config).strip()
    except Exception:
        return 0

    if not text:
        return 0

    # Count MRZ-valid chars and filler '<'
    valid_chars = sum(1 for c in text if c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<")
    filler_chars = text.count("<")
    total_chars = len(text.replace("\n", "").replace(" ", ""))

    if total_chars < 20:
        return 0

    # Score = valid chars + bonus for fillers (MRZ has many '<')
    score = valid_chars + (filler_chars * 2)

    # Bonus if line lengths look like TD1 (30) or TD3 (44)
    lines = [l.strip() for l in text.split("\n") if len(l.strip()) > 20]
    for line in lines:
        if 28 <= len(line) <= 32:
            score += 50  # strong TD1 signal
        elif 40 <= len(line) <= 46:
            score += 50  # strong TD3 signal

    return score


# ── Step E: full OCR on the best crop ────────────────────────────────────────

def ocr_mrz(crop: np.ndarray) -> str:
    """
    Run Tesseract on the MRZ crop. Uses a two-pass strategy:
    1. --psm 6 (uniform block) to get all lines at once
    2. --psm 7 (single line) per-line for potentially higher accuracy
    Returns whichever pass produces cleaner output (more valid MRZ chars, better line lengths).
    """
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    # Upscale if too small — Tesseract needs at least ~50px per character height
    h, w = gray.shape
    if h < 120:
        scale = 120 / h
        gray = cv2.resize(gray, (int(w * scale), 120), interpolation=cv2.INTER_CUBIC)
        h, w = gray.shape

    # Contrast enhancement via CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    whitelist = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<"
    cfg_block = f"--psm 6 --oem 1 -c tessedit_char_whitelist={whitelist}"
    cfg_line  = f"--psm 7 --oem 1 -c tessedit_char_whitelist={whitelist}"

    # Pass 1: block mode
    pil_full = Image.fromarray(gray)
    try:
        text_block = pytesseract.image_to_string(pil_full, config=cfg_block).strip()
    except Exception:
        text_block = ""

    # Pass 2: per-line mode — split strip into individual lines and OCR each
    # Detect line boundaries by finding horizontal white gaps in the binarized strip
    line_crops = _split_mrz_into_lines(gray)
    if len(line_crops) >= 2:
        line_texts = []
        for lc in line_crops:
            pil_line = Image.fromarray(lc)
            try:
                lt = pytesseract.image_to_string(pil_line, config=cfg_line).strip()
            except Exception:
                lt = ""
            line_texts.append(lt)
        text_lines = "\n".join(line_texts)
    else:
        text_lines = text_block  # fallback to block if can't split

    # Pick the better result: more valid chars + line lengths closer to expected
    score_block = _mrz_text_score(text_block)
    score_lines = _mrz_text_score(text_lines)
    log.debug(f"OCR block score={score_block}, per-line score={score_lines}")

    chosen = text_lines if score_lines >= score_block else text_block
    log.debug(f"OCR output (chosen={'per-line' if score_lines >= score_block else 'block'}):\n{chosen}")
    return chosen


def _split_mrz_into_lines(gray: np.ndarray) -> list[np.ndarray]:
    """
    Split a grayscale MRZ strip into individual line images.
    Uses horizontal projection (row sum) to find gaps between text lines.
    Returns list of line image arrays, or empty list if split fails.
    """
    h, w = gray.shape
    # Binarize
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Horizontal projection: sum of dark pixels per row
    proj = binary.sum(axis=1)
    # Smooth projection slightly
    kernel_size = max(3, h // 20)
    proj_smooth = np.convolve(proj, np.ones(kernel_size) / kernel_size, mode="same")

    # Find rows with low projection (gaps between lines)
    threshold = proj_smooth.max() * 0.05  # rows with < 5% of max density = gap
    in_text = proj_smooth > threshold
    # Find transitions
    transitions = np.diff(in_text.astype(int))
    starts = np.where(transitions == 1)[0] + 1
    ends = np.where(transitions == -1)[0] + 1

    if len(starts) == 0 or len(ends) == 0:
        return []

    # Match starts and ends
    if in_text[0]:
        starts = np.concatenate([[0], starts])
    if in_text[-1]:
        ends = np.concatenate([ends, [h]])

    n_lines = min(len(starts), len(ends))
    if n_lines < 2 or n_lines > 4:
        return []  # unexpected number of lines

    pad = 4
    line_crops = []
    for i in range(n_lines):
        y0 = max(0, starts[i] - pad)
        y1 = min(h, ends[i] + pad)
        if y1 - y0 > 5:  # skip tiny fragments
            line_crops.append(gray[y0:y1, :])

    log.debug(f"Split MRZ into {len(line_crops)} line(s)")
    return line_crops


def _mrz_text_score(text: str) -> int:
    """Score OCR text quality for MRZ: higher = more likely correct."""
    if not text:
        return 0
    valid = sum(1 for c in text if c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<")
    fillers = text.count("<")
    lines = [l.strip() for l in text.split("\n") if len(l.strip()) >= 12]
    score = valid + fillers
    for line in lines:
        if 28 <= len(line) <= 32:
            score += 60   # TD1 line bonus
        elif 38 <= len(line) <= 46:
            score += 60   # TD3 line bonus
        elif 30 <= len(line) <= 44:
            score += 30   # partial line bonus
    return score


# ── Fallback: no card quad found — try direct strip on full page ──────────────

def _fallback_direct_strip(img: np.ndarray) -> Optional[np.ndarray]:
    """
    When card quad detection fails (e.g. card fills the entire page),
    fall back to the original morphological approach on the full page image.
    This handles the case where the CNI is photographed very close-up.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel_w = max(20, w // 25)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 1))
    dilated = cv2.dilate(binary, kernel, iterations=2)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    candidates = []
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        if cw / w > 0.30 and ch < h * 0.12:
            candidates.append((x, y, cw, ch))

    if not candidates:
        return None

    candidates.sort(key=lambda r: r[1])

    # Find a cluster of 2-3 adjacent bands
    max_gap = h * 0.05
    best_group = []
    for i in range(len(candidates)):
        group = [candidates[i]]
        for j in range(i + 1, len(candidates)):
            gap = candidates[j][1] - (group[-1][1] + group[-1][3])
            if gap < max_gap:
                group.append(candidates[j])
                if len(group) >= 3:
                    break
        if len(group) >= 2 and len(group) > len(best_group):
            best_group = group

    if not best_group:
        return None

    pad = 8
    x1 = max(0, min(r[0] for r in best_group) - pad)
    y1 = max(0, min(r[1] for r in best_group) - pad)
    x2 = min(w, max(r[0] + r[2] for r in best_group) + pad)
    y2 = min(h, max(r[1] + r[3] for r in best_group) + pad)

    log.debug(f"Fallback strip: y={y1}–{y2}")
    return img[y1:y2, x1:x2]


# ─────────────────────────────────────────────────────────────────────────────
# MRZ STRING NORMALIZATION
# ─────────────────────────────────────────────────────────────────────────────

def _fix_filler_chars(line: str) -> str:
    """
    Fix common OCR misreads of the '<' filler character.
    In MRZ, '<' fillers are frequently read as '6', 'G', or 'K'.
    A run of 2+ of these in a row is almost certainly '<<...' — replace them.
    """
    result = list(line)
    n = len(result)
    for i in range(n):
        if result[i] in ("6", "G", "K"):
            left  = result[i - 1] if i > 0     else "<"
            right = result[i + 1] if i < n - 1 else "<"
            if left in ("<", "6", "G", "K") or right in ("<", "6", "G", "K"):
                result[i] = "<"
    return "".join(result)


def _strip_mrz_line_prefix(line: str) -> str:
    """
    Remove known non-MRZ noise that sometimes appears at the start of OCR lines.

    Two cases:
    A) Doc-type lines (start with 'ID', 'IP', etc.): scan for known 2-char prefix
       within the first 5 characters and strip everything before it.
    B) Data lines (TD3 L2, TD1 L2): should start with a digit or alphanumeric.
       Strip leading alphabetic noise chars (e.g. 'N', 'M', 'BP') until we hit
       a digit or the line clearly starts with a doc-type prefix.
    """
    if not line:
        return line

    # Case A: line starts near a known doc-type prefix
    valid_starts = {"ID", "I<", "IP", "IA", "AC", "PC", "VC"}
    for i in range(min(5, len(line) - 2)):
        if line[i:i+2] in valid_starts:
            if i > 0:
                log.debug(f"Stripped {i} leading chars from MRZ line: '{line[:i]}' removed")
            return line[i:]

    # Case B: if line starts with letters but the SECOND char is a digit,
    # it's likely a single leading noise char — strip it.
    if not line[0].isdigit() and len(line) > 1 and line[1].isdigit():
        log.debug(f"Stripped leading noise char '{line[0]}' from data line")
        return line[1:]

    return line


def normalize_mrz_string(raw: str) -> Optional[tuple[str, list[str], list[int]]]:
    """
    Clean OCR output and detect TD1 (3 × 30) or TD3 (2 × 44) format.
    Returns (format, padded_lines, ocr_lengths) or None if unrecognizable.

    ocr_lengths: the actual length of each line as OCR'd, BEFORE padding.
    This is used downstream to mark check digits in truncated zones as uncertain.

    Handles truncated lines: real CNI photos are often partially cropped.
    We accept lines as short as 30 chars for TD3 and 22 for TD1, then pad with '<'.
    """
    # Strip whitespace from each line, remove empty lines
    lines = [l.strip().replace(" ", "") for l in raw.split("\n") if l.strip()]
    # Sanitize: replace any non-MRZ character with '<'
    lines = [re.sub(r"[^A-Z0-9<]", "<", l) for l in lines]
    # Fix filler misreads
    lines = [_fix_filler_chars(l) for l in lines]
    # Drop very short lines (noise)
    lines = [l for l in lines if len(l) >= 12]
    # Strip known noise prefixes from the start of each line
    lines = [_strip_mrz_line_prefix(l) for l in lines]

    log.debug(f"Cleaned lines: {lines}")

    if not lines:
        return None

    # ── Try TD1: 3 lines of ~30 chars ──────────────────────────────────────
    td1_lines = [l for l in lines if 22 <= len(l) <= 32]
    if len(td1_lines) >= 3:
        ocr_lens = [len(l) for l in td1_lines[:3]]
        padded = [l[:30].ljust(30, "<") for l in td1_lines[:3]]
        log.debug(f"Detected TD1, ocr_lengths={ocr_lens}")
        return "TD1", padded, ocr_lens

    # ── Try TD3: 2 lines of ~44 chars ──────────────────────────────────────
    td3_lines = [l for l in lines if 30 <= len(l) <= 46]
    if len(td3_lines) >= 2:
        ocr_lens = [len(l) for l in td3_lines[:2]]
        padded = [l[:44].ljust(44, "<") for l in td3_lines[:2]]
        log.debug(f"Detected TD3, ocr_lengths={ocr_lens}")
        return "TD3", padded, ocr_lens

    # ── Fallback: concatenate all chars and split by expected length ────────
    all_chars = "".join(lines)
    total = len(all_chars)
    log.debug(f"Fallback concat: {total} total chars")

    if total >= 60:  # minimum viable TD3
        l1 = all_chars[:44].ljust(44, "<")
        l2 = all_chars[44:88].ljust(44, "<")
        ocr_lens = [min(total, 44), max(0, total - 44)]
        log.debug("Reconstructed TD3 from concatenated chars")
        return "TD3", [l1, l2], ocr_lens
    elif total >= 55:  # minimum viable TD1
        l1 = all_chars[:30].ljust(30, "<")
        l2 = all_chars[30:60].ljust(30, "<")
        l3 = all_chars[60:90].ljust(30, "<")
        ocr_lens = [min(total, 30), max(0, min(total - 30, 30)), max(0, total - 60)]
        log.debug("Reconstructed TD1 from concatenated chars")
        return "TD1", [l1, l2, l3], ocr_lens

    return None


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def process_page(img: np.ndarray, debug: bool = False, debug_prefix: str = "") -> MRZResult:
    """Run the full MRZ fraud detection pipeline on a single page image."""

    # Step 1: find the card rectangle in the page
    quad = find_card_contour(img)
    mrz_crop = None

    if quad is not None:
        # Step 2a: deskew the card (corrects tilt and perspective)
        card = deskew_card(img, quad)

        if debug and debug_prefix:
            cv2.imwrite(f"{debug_prefix}_card_deskewed.png", card)
            log.debug(f"Deskewed card saved to {debug_prefix}_card_deskewed.png")

        # Step 2b: find MRZ within the card (tries all 4 orientations)
        mrz_crop = detect_mrz_in_card(card, debug=debug, debug_prefix=debug_prefix)

    if mrz_crop is None:
        # Step 2c: fallback — card quad failed or MRZ not found in card
        # Try direct morphological strip detection on the full page image
        log.debug("Card-first detection failed, trying full-page fallback...")
        mrz_crop = _fallback_direct_strip(img)
        if mrz_crop is not None and debug and debug_prefix:
            cv2.imwrite(f"{debug_prefix}_mrz_crop.png", mrz_crop)
            log.debug(f"Fallback MRZ crop saved to {debug_prefix}_mrz_crop.png")

    if mrz_crop is None:
        log.warning("MRZ zone not found on this page")
        return MRZResult(
            label="INCONCLUSIVE",
            score=-1,
            mrz_format="UNKNOWN",
            anomalies=["MRZ zone not detected on this page"],
        )

    # Step 3: OCR
    raw_text = ocr_mrz(mrz_crop)

    if debug and debug_prefix:
        with open(f"{debug_prefix}_ocr_raw.txt", "w") as f:
            f.write(raw_text)

    # Step 4: normalize — returns (format, padded_lines, ocr_lengths)
    result = normalize_mrz_string(raw_text)

    if result is None:
        log.warning("Could not parse MRZ from OCR output")
        return MRZResult(
            label="INCONCLUSIVE",
            score=-1,
            mrz_format="UNKNOWN",
            raw_mrz=raw_text,
            anomalies=["OCR output does not match TD1 or TD3 format"],
        )

    mrz_format, lines, ocr_lengths = result
    raw_mrz = "\n".join(lines)
    _expected_lens = [30, 30, 30] if mrz_format == "TD1" else [44, 44]
    truncated = any(l < e for l, e in zip(ocr_lengths, _expected_lens))
    if truncated:
        log.info(f"Truncated scan detected: OCR lengths={ocr_lengths} (some check digits unreliable)")

    # Step 5: repair — positional character fixes (O↔0, I↔1, etc.)
    # For TD3, we need to detect old CNI BEFORE repair since its field positions differ.
    # Run a quick format pre-check on the raw (unrepaired) lines.
    _is_old_cni = (mrz_format == "TD3") and _is_old_cni_format(lines[1])

    if mrz_format == "TD1":
        repaired_lines = repair_td1(lines)
    elif _is_old_cni:
        # Old CNI: only repair line 1 (name line, same as standard TD3)
        # Line 2 has names in numeric positions — don't blindly fix digits there
        repaired_lines = [repair_td3([lines[0], lines[1]])[0], lines[1]]
    else:
        repaired_lines = repair_td3(lines)

    repaired_mrz = "\n".join(repaired_lines)

    if debug and debug_prefix:
        with open(f"{debug_prefix}_mrz_repaired.txt", "w") as f:
            f.write(repaired_mrz)

    # Step 6: parse fields — detect old CNI national variant before choosing parser
    if mrz_format == "TD1":
        parsed = parse_td1(repaired_lines)
        checksums = validate_checksums_td1(repaired_lines, ocr_lengths=ocr_lengths)
    else:
        # Check if this is old French CNI national variant (TD3 envelope, non-standard line 2)
        if _is_old_cni_format(repaired_lines[1]):
            log.info("Old French CNI national variant detected — using revised field layout")
            mrz_format = "TD3_OLD_CNI"
            parsed   = parse_old_cni_td3(repaired_lines)
            checksums = validate_checksums_old_cni_td3(repaired_lines, ocr_lengths=ocr_lengths)
        else:
            parsed   = parse_td3(repaired_lines)
            checksums = validate_checksums_td3(repaired_lines, ocr_lengths=ocr_lengths)

    # Step 7: date anomalies — pass checksums so uncertain fields are excluded
    anomalies = check_date_anomalies(parsed, checksums=checksums)

    # Step 8: score
    score, label = compute_score(checksums, anomalies)

    return MRZResult(
        label=label,
        score=score,
        mrz_format=mrz_format,
        checksums=checksums,
        parsed=parsed,
        anomalies=anomalies,
        raw_mrz=raw_mrz,
        repaired_mrz=repaired_mrz,
        debug_info={
            "mrz_zone_found": True,
            "format_detected": mrz_format,
            "truncated_scan": truncated,
            "ocr_lengths": ocr_lengths,
        },
    )


def run(input_path: Path, debug: bool = False) -> MRZResult:
    """
    Entry point. Accepts PDF or image, tries all pages, returns best result.
    Best = highest confidence (VALID > SUSPICIOUS > HIGH_RISK > INCONCLUSIVE).
    """
    suffix = input_path.suffix.lower()

    if suffix == ".pdf":
        pages = pdf_to_images(input_path)
    elif suffix in {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}:
        pages = load_image(input_path)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")

    label_priority = {"VALID": 0, "SUSPICIOUS": 1, "HIGH_RISK": 2, "INCONCLUSIVE": 3}
    best_result = None

    for i, page_img in enumerate(pages):
        prefix = str(input_path.stem) + f"_page{i+1}" if debug else ""
        log.info(f"Processing page {i + 1}/{len(pages)}...")
        result = process_page(page_img, debug=debug, debug_prefix=prefix)
        log.info(f"  → Page {i+1}: {result.label} (score={result.score})")

        if best_result is None:
            best_result = result
        elif label_priority.get(result.label, 99) < label_priority.get(best_result.label, 99):
            best_result = result

    return best_result


# ─────────────────────────────────────────────────────────────────────────────
# REPORT
# ─────────────────────────────────────────────────────────────────────────────

def print_report(result: MRZResult, input_path: Path):
    sep = "─" * 60

    label_icons = {
        "VALID": "✅",
        "SUSPICIOUS": "⚠️",
        "HIGH_RISK": "🚨",
        "INCONCLUSIVE": "❓",
    }

    print(f"\n{sep}")
    print(f"  MRZ FRAUD DETECTION REPORT")
    print(f"  File: {input_path.name}")
    print(sep)
    print(f"  Verdict : {label_icons.get(result.label, '')} {result.label}")
    print(f"  Score   : {result.score}")
    print(f"  Format  : {result.mrz_format}")

    # Show truncation notice if scan was cropped
    if result.debug_info.get("truncated_scan"):
        ocr_lens = result.debug_info.get("ocr_lengths", [])
        expected = [30, 30, 30] if result.mrz_format == "TD1" else [44, 44]
        print(f"  ⚠ Truncated scan: OCR read {ocr_lens} chars (expected {expected})")
        print(f"    Check digits beyond OCR range are marked uncertain [?]")

    if result.parsed:
        p = result.parsed
        print(f"\n  Parsed Fields:")
        print(f"    Document type  : {p.document_type}")
        print(f"    Country        : {p.country}")
        print(f"    Document #     : {p.document_number}")
        print(f"    Surname        : {p.surname}")
        print(f"    Given names    : {p.given_names}")
        print(f"    Birth date     : {p.birth_date}")
        print(f"    Sex            : {p.sex}")
        print(f"    Expiry date    : {p.expiry_date}")
        print(f"    Nationality    : {p.nationality}")

    if result.checksums:
        definite_fail = sum(1 for c in result.checksums if not c.passed and not c.uncertain)
        uncertain_fail = sum(1 for c in result.checksums if not c.passed and c.uncertain)
        passed = sum(1 for c in result.checksums if c.passed)
        print(f"\n  Checksum Results: {passed} passed, {definite_fail} failed, {uncertain_fail} uncertain")
        for cs in result.checksums:
            print(str(cs))

    if result.anomalies:
        print(f"\n  Anomalies:")
        for a in result.anomalies:
            print(f"    ⚠  {a}")

    if result.repaired_mrz:
        print(f"\n  MRZ (repaired):")
        for line in result.repaired_mrz.split("\n"):
            print(f"    {line}")

    print(sep)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="MRZ fraud detector for French CNI (TD1 / TD3 formats)",
    )
    parser.add_argument("input", help="Path to PDF or image file")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Save intermediate artifacts (MRZ crop, OCR text, repaired MRZ)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable DEBUG-level logging",
    )
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: file not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    try:
        result = run(input_path, debug=args.debug)
        print_report(result, input_path)

        # Exit code: 0=VALID, 1=SUSPICIOUS, 2=HIGH_RISK, 3=INCONCLUSIVE
        exit_codes = {"VALID": 0, "SUSPICIOUS": 1, "HIGH_RISK": 2, "INCONCLUSIVE": 3}
        sys.exit(exit_codes.get(result.label, 3))

    except Exception as e:
        log.error(f"Fatal error: {e}", exc_info=args.verbose)
        sys.exit(3)


if __name__ == "__main__":
    main()