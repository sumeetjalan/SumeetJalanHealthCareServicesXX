"""Step 1: entity-relation triple extraction -> {head, relation, tail, provenance}.

Two interchangeable extractors:
- extract_rules(): deterministic cue-phrase extractor over canonical entities (offline, no API key).
- extract_llm():   LangChain structured-output extractor (temperature = extraction_temperature = 0.1).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from src.config import settings
from src.ingestion.models import EDGE_TYPES, Chunk, Triple
from src.ingestion.normalize import Terminology, _norm, get_terminology


@dataclass
class Rule:
    cue: str
    relation: str
    head: tuple[str, ...]
    tail: tuple[str, ...]
    weight: float = 1.0
    swap: bool = False      # emit (tail, relation, head)
    multi: bool = False     # emit for every tail-type entity after the cue


RULES = [
    Rule("inhibits", "INHIBITS_CYP", ("Drug",), ("Enzyme",), 1.5),
    Rule("metabolized by", "METABOLIZED_BY", ("Drug",), ("Enzyme",), 1.2),
    Rule("interacts with", "INTERACTS_WITH", ("Drug",), ("Drug",), 1.8),
    Rule("contraindicated (?:in|with)", "CONTRAINDICATED_IN", ("Drug",), ("Drug", "Condition"), 2.0),
    Rule("prior authorization under", "REQUIRES_PRIOR_AUTH", ("Drug",), ("Policy",), 1.6),
    Rule("requires documented renal function for patients with", "GOVERNED_BY", ("Policy",), ("Condition",), 1.3, swap=True),
    Rule("dose adjustment for", "DOSE_ADJUST_FOR", ("Drug",), ("Condition",), 1.6),
    Rule("reviewed under", "GOVERNED_BY", ("Condition",), ("Policy",), 1.3),
    Rule("billed (?:as|under)", "BILLED_AS", ("Drug",), ("Code",), 1.0),
    Rule("treats", "TREATS", ("Drug",), ("Condition",), 1.0),
    Rule("treated with", "TREATS", ("Condition",), ("Drug",), 1.0, swap=True, multi=True),
    Rule("governed by", "GOVERNED_BY", ("Drug",), ("Policy",), 1.2),
    Rule("per", "GOVERNED_BY", ("Condition",), ("Policy",), 1.0),
]


def _mentions(sentence: str, term: Terminology) -> list[tuple[int, int, str]]:
    """(start, end, entity_id) over the normalized sentence, longest alias first, no overlaps."""
    s = f" {_norm(sentence)} "
    taken: list[tuple[int, int, str]] = []
    for alias in sorted(term.alias, key=len, reverse=True):
        for m in re.finditer(rf" {re.escape(alias)} ", s):
            a, b = m.start() + 1, m.end() - 1
            if all(b <= x or a >= y for x, y, _ in taken):
                taken.append((a, b, term.alias[alias]))
    return sorted(taken), s


def extract_rules(chunk: Chunk, term: Terminology | None = None) -> list[Triple]:
    term = term or get_terminology()
    out: list[Triple] = []
    seen: set[tuple] = set()

    def add(h, r, t, w):
        if h != t and (h, r, t) not in seen:
            seen.add((h, r, t))
            out.append(Triple(head=h, relation=r, tail=t, provenance=chunk.chunk_id, weight=w))

    for sent in re.split(r"(?<=[.;])\s+|\n", chunk.text):
        if not sent.strip():
            continue
        ments, norm = _mentions(sent, term)
        types = lambda e: term.lookup(e)["type"]
        if sent.lstrip().startswith("|"):  # table row: two drugs on a row == interaction pair
            drugs = [e for _, _, e in ments if types(e) == "Drug"]
            if len(drugs) >= 2 and "major" in norm:
                add(drugs[0], "INTERACTS_WITH", drugs[1], 1.8)
            continue
        for rule in RULES:
            for cm in re.finditer(rf" {rule.cue} ", norm):
                before = [(a, e) for a, b, e in ments if b <= cm.start() + 1 and types(e) in rule.head]
                after = [(a, e) for a, b, e in ments if a >= cm.end() - 1 and types(e) in rule.tail]
                if not before or not after:
                    continue
                head = before[-1][1]
                tails = [e for _, e in after] if rule.multi else [after[0][1]]
                for tail in tails:
                    add(*((tail, rule.relation, head) if rule.swap else (head, rule.relation, tail)), rule.weight)
    return out


def extract_llm(chunk: Chunk, llm=None) -> list[Triple]:
    """LLM extraction with controlled edge vocabulary; entities resolved to canonical IDs afterwards."""
    from pydantic import BaseModel

    class Raw(BaseModel):
        head: str
        relation: str
        tail: str

    class Raws(BaseModel):
        triples: list[Raw]

    if llm is None:
        from src.graph.llm import get_llm
        llm = get_llm(temperature=settings.extraction_temperature)
    prompt = (f"Extract clinical relations from the text as head/relation/tail. Relation must be one of "
              f"{EDGE_TYPES}. Use entity names exactly as written.\n\nTEXT:\n{chunk.text}")
    raws = llm.with_structured_output(Raws).invoke(prompt).triples
    term, res = get_terminology(), []
    for r in raws:
        h, t = term.resolve(r.head), term.resolve(r.tail)
        if h and t and r.relation in EDGE_TYPES and h != t:
            res.append(Triple(head=h, relation=r.relation, tail=t, provenance=chunk.chunk_id))
    return res


def extract(chunk: Chunk) -> list[Triple]:
    if settings.llm_provider == "offline":
        return extract_rules(chunk)
    try:
        return extract_llm(chunk) or extract_rules(chunk)
    except Exception:
        return extract_rules(chunk)
