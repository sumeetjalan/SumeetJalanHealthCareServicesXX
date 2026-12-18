"""PHI redaction (HIPAA Safe Harbor identifiers + India DISHA-relevant ones). Pure functions, no I/O."""
from __future__ import annotations

import re

_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("AADHAAR", re.compile(r"\b\d{4}\s\d{4}\s\d{4}\b")),
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("PHONE", re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}\b")),
    ("MRN", re.compile(r"\b(?:MRN|medical record(?: number| no\.?)?)\s*[:#]?\s*[A-Z0-9-]{5,}\b", re.I)),
    ("DOB", re.compile(r"\b(?:DOB|date of birth|born(?: on)?)\s*[:#]?\s*[\w/ ,.-]{6,20}\d{2,4}\b", re.I)),
    ("DATE", re.compile(r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2})\b")),
    ("IP", re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")),
    ("PATIENT_NAME", re.compile(r"\b(?i:patient|pt)\s*(?i:name)?\s*[:\-]?\s*(?:Mr\.|Mrs\.|Ms\.|Dr\.)?\s*[A-Z][a-z]+(?:\s[A-Z][a-z]+){0,2}\b")),
    ("TITLED_NAME", re.compile(r"\b(?:Mr|Mrs|Ms)\.\s[A-Z][a-z]+(?:\s[A-Z][a-z]+)?\b")),
]


def redact(text: str) -> tuple[str, dict[str, int]]:
    """Return (redacted_text, {identifier_type: count})."""
    counts: dict[str, int] = {}
    for label, pat in _PATTERNS:
        text, n = pat.subn(f"[REDACTED_{label}]", text)
        if n:
            counts[label] = n
    return text, counts


def contains_phi(text: str) -> bool:
    return bool(redact(text)[1])
