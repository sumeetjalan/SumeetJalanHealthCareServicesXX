"""Step 1 (data format): load clinical PDFs, DOCX SOPs and FHIR/JSON into text docs."""
from __future__ import annotations

import json
from pathlib import Path


def _fhir_to_text(bundle: dict) -> str:
    """Flatten FHIR MedicationKnowledge resources into extractable prose, keeping resource headers."""
    lines = []
    for entry in bundle.get("entry", []):
        r = entry.get("resource", {})
        if r.get("resourceType") != "MedicationKnowledge":
            continue
        drug = (r.get("code") or {}).get("text", "")
        lines.append(f"## MedicationKnowledge {r.get('id', drug)}")
        for c in r.get("contraindication", []):
            lines.append(f"{drug} is contraindicated with {c.get('display', '')}.")
        if r.get("intendedUse"):
            lines.append(f"Atrial fibrillation is treated with {drug}." if "fibrillation" in r["intendedUse"]
                         else f"{drug} treats {r['intendedUse']}.")
    return "\n".join(lines)


def load_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in (".md", ".txt"):
        return path.read_text()
    if suffix == ".json":
        return _fhir_to_text(json.loads(path.read_text()))
    if suffix == ".docx":
        import docx
        d = docx.Document(str(path))
        out = []
        for p in d.paragraphs:
            if p.style.name.startswith("Heading"):
                out.append(f"## {p.text}")
            elif p.text.strip():
                out.append(p.text)
        for t in d.tables:
            for row in t.rows:
                out.append("| " + " | ".join(c.text for c in row.cells) + " |")
        return "\n".join(out)
    if suffix == ".pdf":
        from pypdf import PdfReader
        return "\n".join((pg.extract_text() or "") for pg in PdfReader(str(path)).pages)
    raise ValueError(f"unsupported file type: {path}")


def load_corpus(data_dir: str) -> dict[str, str]:
    """doc_id -> text for every supported file in data_dir (terminology.json excluded)."""
    docs = {}
    for p in sorted(Path(data_dir).iterdir()):
        if p.name == "terminology.json" or p.suffix.lower() not in (".md", ".txt", ".json", ".docx", ".pdf"):
            continue
        docs[p.stem] = load_file(p)
    return docs
