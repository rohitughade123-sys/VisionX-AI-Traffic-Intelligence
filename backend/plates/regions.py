"""Region-aware license plate format validation and position-aware character correction."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

_CFG_PATH = Path(__file__).resolve().parent / "regions.yaml"
_CFG_CACHE: dict[str, Any] | None = None


def load_config() -> dict[str, Any]:
    global _CFG_CACHE
    if _CFG_CACHE is None:
        with open(_CFG_PATH, "r", encoding="utf-8") as f:
            _CFG_CACHE = yaml.safe_load(f)
    return _CFG_CACHE


def clean_plate_text(raw: str) -> str:
    """Normalize raw OCR text: uppercase, strip non-alphanumeric, strip standalone IND prefix."""
    cfg = load_config()
    text = re.sub(r"[^A-Z0-9]", "", (raw or "").upper())
    # Strip leading noise tokens like IND only when remaining text still looks like a full plate (>=7 chars)
    for tok in cfg.get("noise_tokens", []):
        if text.startswith(tok) and len(text) - len(tok) >= 7:
            text = text[len(tok):]
            break
    return text


def _parse_pattern(pattern: str) -> list[tuple[str, str]]:
    """Parse pattern like DD'BH'DDDDLL into tokens: ('D',''), ('LIT','B'), ('LIT','H'), ..."""
    tokens: list[tuple[str, str]] = []
    i = 0
    while i < len(pattern):
        if pattern[i] == "'":
            j = pattern.index("'", i + 1)
            for ch in pattern[i + 1 : j]:
                tokens.append(("LIT", ch))
            i = j + 1
        else:
            tokens.append((pattern[i], ""))
            i += 1
    return tokens


@dataclass
class ValidationResult:
    text: str
    valid: bool
    region_code: str | None = None
    region_label: str | None = None
    corrections: list[dict[str, Any]] = field(default_factory=list)
    score: float = 0.0  # Higher = stronger format fit


def _try_template(
    text: str,
    pattern: str,
    regex: str,
    state_codes: set[str] | None,
    char_probs: list[float] | None,
    to_letter: dict[str, str],
    to_digit: dict[str, str],
    max_corrections: int = 2,
) -> tuple[str, list[dict[str, Any]], float] | None:
    tokens = _parse_pattern(pattern)
    if len(text) != len(tokens):
        return None

    chars = list(text)
    corrections: list[dict[str, Any]] = []

    for idx, (kind, lit) in enumerate(tokens):
        ch = chars[idx]
        prob = char_probs[idx] if char_probs and idx < len(char_probs) else 0.7

        if kind == "LIT":
            if ch == lit:
                continue
            # Allow lookalike fix to literal only if plausible
            mapped = to_letter.get(ch) if lit.isalpha() else to_digit.get(ch)
            if mapped == lit and prob < 0.92:
                corrections.append({"pos": idx, "from": ch, "to": lit, "reason": "template_literal"})
                chars[idx] = lit
            else:
                return None
        elif kind == "L":
            if ch.isalpha():
                continue
            if ch in to_letter and prob < 0.92:
                corrections.append({"pos": idx, "from": ch, "to": to_letter[ch], "reason": "digit_to_letter"})
                chars[idx] = to_letter[ch]
            else:
                return None
        elif kind == "D":
            if ch.isdigit():
                continue
            if ch in to_digit and prob < 0.92:
                corrections.append({"pos": idx, "from": ch, "to": to_digit[ch], "reason": "letter_to_digit"})
                chars[idx] = to_digit[ch]
            else:
                return None

    if len(corrections) > max_corrections:
        return None

    candidate = "".join(chars)
    if not re.match(regex, candidate):
        return None

    bonus = 1.0
    if state_codes is not None:
        prefix = candidate[:2]
        if prefix not in state_codes:
            return None
        bonus = 1.25  # Validated against official state code list

    # Penalize each correction slightly so exact matches always win
    fit_score = bonus - 0.12 * len(corrections)
    return candidate, corrections, fit_score


def validate_plate(
    raw_text: str,
    char_probs: list[float] | None = None,
    region_hint: str | None = None,
    preferred_region: str | None = None,
) -> ValidationResult:
    """
    Validate and (when format-justified) correct a plate string across configured regions.
    Never rejects an unknown international plate solely for not matching a hardcoded country:
    if no template matches but text is 4-10 alphanumeric with at least one letter and digit,
    returns valid=False with the cleaned text preserved and zero blind swaps.
    """
    cfg = load_config()
    text = clean_plate_text(raw_text)
    if len(text) < 4 or len(text) > 12:
        return ValidationResult(text=text, valid=False)
    for bad in cfg.get("reject_substrings", []):
        if bad in text:
            return ValidationResult(text="", valid=False)

    to_letter = cfg["lookalikes"]["to_letter"]
    to_digit = cfg["lookalikes"]["to_digit"]
    regions = cfg["regions"]

    # Order regions: preferred_region or OCR region_hint first, then Indian, then international
    hint_map = {
        "turkey": ["TR"],
        "tr": ["TR"],
        "india": ["IN-BH", "IN"],
        "in": ["IN-BH", "IN"],
        "uk": ["GB"],
        "gb": ["GB"],
        "united kingdom": ["GB"],
        "france": ["EU-FR-IT"],
        "italy": ["EU-FR-IT"],
        "spain": ["EU-ES"],
        "usa": ["US-CA"],
        "us": ["US-CA"],
        "canada": ["US-CA"],
        "australia": ["NZ-AU"],
        "new zealand": ["NZ-AU"],
    }
    boosted: set[str] = set()
    for h in (preferred_region, region_hint):
        if h:
            hl = h.strip().lower()
            boosted.update(hint_map.get(hl, []))
            if h in regions:
                boosted.add(h)

    best: ValidationResult | None = None
    for code, rdef in regions.items():
        sc = set(rdef["state_codes"]) if "state_codes" in rdef else None
        for tpl in rdef.get("templates", []):
            res = _try_template(
                text=text,
                pattern=tpl["pattern"],
                regex=tpl["regex"],
                state_codes=sc,
                char_probs=char_probs,
                to_letter=to_letter,
                to_digit=to_digit,
            )
            if res is None:
                continue
            cand, corrs, fit = res
            if code in boosted:
                fit += 0.2
            if best is None or fit > best.score:
                best = ValidationResult(
                    text=cand,
                    valid=True,
                    region_code=code,
                    region_label=rdef.get("label", code),
                    corrections=corrs,
                    score=fit,
                )

    if best is not None:
        return best

    # Unknown / generic international fallback: keep cleaned text untouched, no blind swaps
    has_alpha = any(c.isalpha() for c in text)
    has_digit = any(c.isdigit() for c in text)
    generic_ok = 4 <= len(text) <= 10 and (has_alpha or has_digit)
    return ValidationResult(
        text=text,
        valid=False,
        region_code=None,
        region_label=None,
        corrections=[],
        score=0.25 if (generic_ok and has_alpha and has_digit) else 0.0,
    )
