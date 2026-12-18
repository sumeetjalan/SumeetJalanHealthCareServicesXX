"""Shared data models for the ingestion + retrieval pipeline."""
from __future__ import annotations

from pydantic import BaseModel, Field

EDGE_TYPES = [
    "INTERACTS_WITH", "INHIBITS_CYP", "METABOLIZED_BY", "CONTRAINDICATED_IN",
    "DOSE_ADJUST_FOR", "REQUIRES_PRIOR_AUTH", "BILLED_AS", "TREATS",
    "GOVERNED_BY", "HAS_ALIAS",
]


class Triple(BaseModel):
    head: str
    relation: str
    tail: str
    provenance: str                      # chunk_id
    weight: float = 1.0


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    section: str = ""
    text: str
    token_count: int
    entity_ids: list[str] = Field(default_factory=list)   # chunk -> entities


class Entity(BaseModel):
    entity_id: str                       # canonical node id, e.g. RXN:11289
    name: str
    type: str                            # Drug | Condition | Policy | Enzyme | Code | Outcome
    aliases: list[str] = Field(default_factory=list)
    chunk_ids: list[str] = Field(default_factory=list)    # entity -> chunks
    description: str = ""


class Edge(BaseModel):
    source: str
    relation: str
    target: str
    weight: float = 1.0
    provenance: list[str] = Field(default_factory=list)   # chunk_ids
    doc_id: str = ""
