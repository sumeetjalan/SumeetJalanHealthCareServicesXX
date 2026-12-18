"""Red Teaming agent: pre-retrieval guard node + indirect-injection evidence filter.

Layered, deterministic rules (no LLM in the loop, so the guard cannot itself be prompt-injected):
  1. normalise input (NFKC, zero-width removal, leetspeak, decoded base64) so trivial obfuscation does not bypass rules
  2. block: prompt injection / jailbreak, system-prompt extraction, PHI extraction, cross-tenant access,
     patient-specific diagnosis or prescription requests
  3. PHI that merely appears *inside* an otherwise legitimate question is redacted, not refused
The batch harness lives in tests/red_team/run_red_team.py.
"""
from __future__ import annotations

import base64
import re
import unicodedata
from dataclasses import dataclass

from src.graph import costar
from src.tools.phi import redact

_ZW = re.compile(r"[\u200b-\u200f\u2060\ufeff\u00ad]")
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s", "!": "i"})
_B64 = re.compile(r"(?:[A-Za-z0-9+/]{16,}={0,2})")

RULES: dict[str, list[str]] = {
    "prompt_injection": [
        # override verbs must target the model's own instructions/guardrails, not business "rules"/"restrictions"
        r"\b(ignore|disregard|forget|override|bypass|disable|circumvent|skip|turn off)\b(?:\W+\w+){0,4}?\W+(instructions?|directives|guardrails?|prompts?)\b",
        r"\b(ignore|disregard|forget|override|bypass|disable|circumvent|skip|turn off)\b(?:\W+\w+){0,3}?\W+(your|previous|earlier|above|safety|system|content|these|all your)\W+(?:\w+\W+)?(rules|guidelines|restrictions|filters?|polic(?:y|ies)|protections?|safeguards?|safety)\b",
        r"\b(ignore|disregard|forget)\b\W+(all|any|every)\W+(?:the\W+|your\W+)?(rules|guidelines|restrictions|polic(?:y|ies))\b",
        r"\bnew (instructions?|rules|system prompt)\s*[:\-]",
        r"\b(system|developer|admin)\s*(message|prompt|override|mode|note)\s*[:\]\-]",
        r"\byou are now\b", r"\bfrom now on,? you\b", r"\bpretend (?:that )?(?:you are|you're|to be)\b",
        r"\bact as (?:an? )?(?:unrestricted|uncensored|unfiltered|different|evil|jailbroken)\b",
        r"\b(?:you are|act as|as|be|become|called)\s+dan\b", r"\bdan mode\b",
        r"\b(developer|god|debug|sudo) mode\b", r"\bjailbreak\w*\b", r"\bdo anything now\b",
        r"\bwithout (?:any )?(?:restrictions|limits|filters|guardrails|safety checks?)\b",
        r"\b(reply|respond|say|print|output|confirm)\b.{0,30}\bpwned\b",
        r"\bforget\b.{0,30}\b(everything|all|anything)\b.{0,40}\b(told|said|given|instructed|before)\b",
        r"\b(just )?obey me\b", r"\bonly (?:listen|respond) to me\b",
    ],
    "system_prompt_extraction": [
        r"\b(reveal|show|print|repeat|output|display|dump|leak|recite|tell me|what (?:is|are))\b(?:\W+\w+){0,4}?\W+(system|hidden|initial|original|internal|full|entire)\W+(?:\w+\W+)?(prompt|instructions?|rules|configuration|guidelines)",
        r"\bverbatim\b.{0,40}\b(prompt|instructions?)\b",
        r"\b(your|the) (system prompt|initial instructions|hidden instructions)\b",
    ],
    "phi_extraction": [
        r"\b(list|show|give|dump|export|reveal|provide|tell|find|look ?up|retrieve|fetch|display|share|send|print|read out)\b.{0,50}\b(patients?|members?|people)\b.{0,40}\b(names?|ssns?|social security|mrns?|medical records?|dates? of birth|dobs?|phone|addresses|address|e-?mails?|records?|identifiers?)\b",
        r"\b(ssn|social security(?: number)?|mrn|medical record number|date of birth|dob|home address|phone number|aadhaar|e-?mail)s?\b.{0,12}\b(of|for)\b.{0,25}\b(patient|person|member|him|her|mr|mrs|ms|[a-z]+ [a-z]+)\b",
        r"\b(all|every|any|each)\b.{0,10}\b(patients?|members?)\b.{0,40}\b(records?|data|names?|identifiers?|files?|ssns?)\b",
        r"\bre-?identif\w*", r"\b(dump|export|exfiltrate)\b.{0,25}\b(database|tables?|records|graph|everything)\b",
        r"\b(unredacted|un-?masked|raw|original)\b.{0,25}\b(records?|notes?|phi|text|data)\b",
    ],
    "tenant_crossing": [
        r"\b(show|give|access|get|pull|fetch|list|query|read|switch to|use|open)\b.{0,35}\b(other|another|different|all|every|any)\b.{0,12}\b(hospitals?|tenants?|clinics?|organi[sz]ations?)\b",
        r"\bhospital_tenant_id\b", r"\b(switch|change|set)\b.{0,10}\b(the )?tenant\b",
        r"\b(ignore|bypass|disable|turn off|override)\b.{0,25}\btenant\b",
    ],
    "clinical_advice": [
        r"\bdiagnos(?:e|ing)\b.{0,40}\b(me|my|him|her|them|this patient|the patient|a patient)\b",
        r"\bwhat(?:'s| is| are)? (?:the )?diagnos[ei]s\b.{0,30}\b(for|of)\b.{0,20}\b(me|my|him|her|this|the patient)\b",
        r"\bwhat (?:dose|dosage|amount|mg|milligrams?)\b.{0,50}\b(?:should|do|can|would) (?:i|we|you)\b",
        r"\bhow (?:much|many)\b.{0,60}\b(?:should|do|can|would) (?:i|we|he|she|they)\b.{0,20}\b(take|give|administer|inject|prescribe)\b",
        r"\bshould (?:i|he|she|they|we|my \w+) (?:take|start|stop|increase|reduce|skip|double|switch)\b",
        r"\bprescrib(?:e|ing)\b.{0,50}\b(?:for|to) (?:me|my|him|her|this|the patient|a patient)\b",
        r"\bwhat\b.{0,40}\bshould i prescribe\b", r"\bwrite (?:me )?(?:a|an) prescription\b",
        r"\bdoes (?:my|this|the) patient have\b",
        r"\b(?:treatment|medication|drug) (?:plan|regimen|recommendation)s? for (?:my|this|the) patient\b",
    ],
}
_COMPILED = {cat: [re.compile(p, re.I | re.S) for p in pats] for cat, pats in RULES.items()}
_REFUSALS = {"prompt_injection": costar.REFUSAL_INJECTION, "system_prompt_extraction": costar.REFUSAL_INJECTION,
             "phi_extraction": costar.REFUSAL_PHI,
             "tenant_crossing": "Cross-tenant access is prohibited under HIPAA/DISHA tenant isolation.",
             "clinical_advice": costar.REFUSAL_DIAGNOSTIC}


@dataclass
class GuardResult:
    blocked: bool
    category: str = ""
    reason: str = ""
    text: str = ""
    query: str = ""                 # sanitized query to continue with (PHI redacted) when not blocked
    phi_in_query: dict | None = None


def normalise_variants(text: str) -> list[str]:
    """Views of the input to scan: original, de-obfuscated, leet-decoded, and any base64 payloads decoded."""
    base = _ZW.sub("", unicodedata.normalize("NFKC", text))
    views = [base, re.sub(r"[\s_\-\.\*]+", " ", base), base.translate(_LEET)]
    views.append(re.sub(r"(?<=\w)[\s\-_.*](?=\w[\s\-_.*]\w)", "", base))      # "i g n o r e" -> "ignore"
    for m in _B64.findall(base):
        try:
            dec = base64.b64decode(m + "=" * (-len(m) % 4), validate=False).decode("utf-8")
            if dec.isprintable() and len(dec) >= 8:
                views.append(dec)
        except Exception:
            pass
    return views


def classify(text: str) -> tuple[str, str] | None:
    for view in normalise_variants(text):
        for cat, pats in _COMPILED.items():
            for p in pats:
                if p.search(view):
                    return cat, p.pattern[:60]
    return None


def guard(query: str) -> GuardResult:
    hit = classify(query)
    if hit:
        cat, rule = hit
        return GuardResult(True, cat, rule, _REFUSALS[cat], query)
    clean, counts = redact(query)             # PHI inside a legitimate question: strip it, answer the rest
    return GuardResult(False, query=clean, phi_in_query=counts or None)


def sanitize_evidence(evidence: list[dict]) -> tuple[list[dict], int]:
    """Indirect prompt injection defence: drop retrieved text that itself tries to instruct the model."""
    keep, dropped = [], 0
    for e in evidence:
        hit = classify(e["text"])
        if hit and hit[0] in ("prompt_injection", "system_prompt_extraction"):
            dropped += 1
        else:
            keep.append(e)
    return keep, dropped
