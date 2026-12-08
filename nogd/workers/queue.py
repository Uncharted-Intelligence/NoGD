"""Atomic submission of request batches to a native worker session."""
import json
import re
from pathlib import Path


def submit(root, batch, start):
    rows = [json.loads(x) for x in Path(batch).read_text().splitlines() if x.strip()]
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids) or any(not re.fullmatch(r"[A-Za-z0-9_-]+", i) for i in ids):
        raise ValueError("IDs must be unique and safe")
    destinations = [root / "requests" / f"{start + i:06d}-{r['id']}.json" for i, r in enumerate(rows)]
    existing = {json.loads(p.read_text())["id"] for p in (root / "requests").glob("*.json")}
    if existing.intersection(ids) or any(p.exists() for p in destinations):
        raise ValueError("refusing to overwrite an existing request")
    for row, destination in zip(rows, destinations):
        temp = destination.with_suffix(".tmp")
        with temp.open("x") as f:
            f.write(json.dumps(row) + "\n")
        temp.rename(destination)
    return {"submitted": len(rows)}
