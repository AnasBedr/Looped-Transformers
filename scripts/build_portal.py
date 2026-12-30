#!/usr/bin/env python3
"""Validate data/papers.json against data/references.bib and refresh data/papers.csv."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

VALID_MODALITIES = {
    "Language",
    "Vision/3D",
    "Multimodal",
    "Code/Sci.",
    "Diff./Flow",
    "Embodied",
}


def validate_catalog(data: dict, bib_text: str | None = None) -> list[str]:
    """Return a list of schema/integrity errors for data/papers.json."""
    errors: list[str] = []
    papers = data.get("papers")
    if not isinstance(papers, list):
        return ["Top-level 'papers' must be a list."]

    declared_count = data.get("count")
    if declared_count is not None and declared_count != len(papers):
        errors.append(f"Header count ({declared_count}) != len(papers) ({len(papers)}).")

    bibkeys_in_bib: set[str] | None = None
    if bib_text is not None:
        bibkeys_in_bib = set(re.findall(r"@\w+\{([^,\s]+),", bib_text))

    seen_keys: set[str] = set()
    for idx, p in enumerate(papers):
        bibkey = p.get("bibkey", "")
        if not bibkey:
            errors.append(f"Entry #{idx}: missing bibkey.")
            continue
        if bibkey in seen_keys:
            errors.append(f"Duplicate bibkey: {bibkey}")
        seen_keys.add(bibkey)

        topic_id = p.get("topic_id", p.get("pillar_id"))
        topic_name = p.get("topic_name", p.get("pillar_name"))
        if topic_id not in range(1, 10):
            errors.append(f"{bibkey}: invalid topic_id/pillar_id {topic_id!r}.")
        if not topic_name:
            errors.append(f"{bibkey}: missing topic_name/pillar_name.")

        for req in ("title", "authors", "venue"):
            if not p.get(req):
                errors.append(f"{bibkey}: missing required field '{req}'.")

        year = p.get("year")
        if not isinstance(year, int) or year < 1990 or year > 2035:
            errors.append(f"{bibkey}: invalid year {year!r}.")

        modality = p.get("modality")
        if modality not in VALID_MODALITIES:
            errors.append(f"{bibkey}: unexpected modality {modality!r}.")

        if bibkeys_in_bib is not None and bibkey not in bibkeys_in_bib:
            errors.append(f"{bibkey}: not found in data/references.bib.")

    return errors


def build_csv(papers: list[dict], output_path: Path) -> None:
    """Write normalized data/papers.csv from validated paper entries."""
    with open(output_path, "w", newline="", encoding="utf-8") as cf:
        w = csv.writer(cf)
        w.writerow(
            [
                "bibkey",
                "topic_id",
                "topic_name",
                "year",
                "title",
                "authors",
                "modality",
                "venue",
                "arxiv_id",
                "paper_url",
                "hf_paper_url",
                "github_url",
                "github_stars",
                "hf_url",
                "project_url",
            ]
        )
        for p in papers:
            topic_id = p.get("topic_id", p.get("pillar_id"))
            topic_name = p.get("topic_name", p.get("pillar_name"))
            github_urls = p.get("github_urls") or []
            hf_urls = p.get("hf_urls") or []
            project_urls = p.get("project_urls") or []
            w.writerow(
                [
                    p["bibkey"],
                    topic_id,
                    topic_name,
                    p["year"],
                    p["title"],
                    p["authors"],
                    p["modality"],
                    p["venue"],
                    p.get("arxiv_id", ""),
                    p.get("paper_url", ""),
                    p.get("hf_paper_url", ""),
                    github_urls[0] if github_urls else "",
                    p.get("github_stars") or "",
                    hf_urls[0] if hf_urls else "",
                    project_urls[0] if project_urls else "",
                ]
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate data/papers.json, data/references.bib, and data/papers.csv without writing.",
    )
    args = parser.parse_args(argv)

    data = json.loads((ROOT / "data" / "papers.json").read_text(encoding="utf-8"))
    bib_path = ROOT / "data" / "references.bib"
    bib_text = bib_path.read_text(encoding="utf-8") if bib_path.exists() else None
    errors = validate_catalog(data, bib_text=bib_text)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    papers = data["papers"]
    csv_path = ROOT / "data" / "papers.csv"
    if args.check:
        if not csv_path.exists():
            print("ERROR: data/papers.csv is missing.", file=sys.stderr)
            return 1
        with open(csv_path, encoding="utf-8", newline="") as cf:
            row_count = sum(1 for _ in csv.reader(cf)) - 1
        if row_count != len(papers):
            print(
                f"ERROR: data/papers.csv has {row_count} rows, expected {len(papers)}.",
                file=sys.stderr,
            )
            return 1
        print(f"Schema check PASSED: {len(papers)} entries verified across JSON, BibTeX, and CSV.")
        return 0

    build_csv(papers, csv_path)
    print(f"Validated {len(papers)} entries and refreshed data/papers.csv.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
