"""Inspect Reactome enrichment for Study 1 consensus leads and PubMed novelty abstracts."""

from __future__ import annotations

import json
from pathlib import Path

BASE = Path("/Users/garrettgloeb/.gemini/antigravity/scratch/cellgemma-studies")


def main() -> None:
    for fn in ("results/reactome_leads_up.json", "results/reactome_leads_dn.json"):
        p = BASE / fn
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        pws = d.get("pathways", [])
        print(f"=== {fn}: {len(pws)} sig pathways (FDR < 0.05) ===")
        for pw in pws[:12]:
            ent = pw.get("entities", {})
            stid = pw.get("stId", "")
            name = pw.get("name", "")[:62]
            fdr = ent.get("fdr", 1.0)
            found = ent.get("found", 0)
            total = ent.get("total", 0)
            print(f"  {stid}: {name:62s} | fdr={fdr:.2e} | {found}/{total}")

    abs_p = BASE / "data/pubmed_novelty_abs.json"
    if abs_p.exists():
        print("\n=== PubMed Novelty Check Abstracts ===")
        for a in json.loads(abs_p.read_text(encoding="utf-8")):
            print(f"  PMID:{a['pmid']} | {a.get('pubdate')} | DOI:{a.get('doi')} | {a.get('title')}")


if __name__ == "__main__":
    main()
