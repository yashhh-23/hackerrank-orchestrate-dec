"""Broadened anti-hardcoding lint scanning code/ outside tests and precomputed cards."""

from __future__ import annotations

import contextlib
import re
import sqlite3
from pathlib import Path

ID_PATTERN = re.compile(
    r"\b(?:case|ad|scope|delivery|ab-test|outcome-report|secondary-report|video-segment|ad-limit)_\d+\b"
)


def run_anti_hardcoding_lint(code_dir: str | Path, dataset_dir: str | Path) -> dict[str, object]:
    """Scan agent/evaluation Python source for literal dataset IDs or brand/campaign slugs."""
    code_path = Path(code_dir)
    ds_path = Path(dataset_dir)

    media_dir = ds_path / "media"
    brand_slugs = {
        p.name.lower()
        for p in media_dir.iterdir()
        if p.is_dir() and len(p.name) >= 4
    } if media_dir.exists() else set()

    ads_db = (ds_path / "ads.sqlite").resolve()
    with contextlib.closing(sqlite3.connect(f"{ads_db.as_uri()}?mode=ro", uri=True)) as con:
        brands = {r[0].lower() for r in con.execute("SELECT DISTINCT brand FROM ads") if len(r[0]) >= 4}
    forbidden_names = brand_slugs | brands

    violations: list[dict[str, str]] = []
    for py_file in sorted(code_path.rglob("*.py")):
        rel = py_file.relative_to(code_path).as_posix()
        if rel.startswith("tests/") or rel.startswith("creative_cards/"):
            continue
        text = py_file.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            # Ignore comments and docstrings? Keep simple: check non-comment code lines
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            for m in ID_PATTERN.finditer(line):
                violations.append({"file": rel, "line": str(lineno), "match": m.group(0), "kind": "literal_id"})
            low = line.lower()
            for name in sorted(forbidden_names):
                if re.search(rf"['\"]{re.escape(name)}['\"]", low):
                    violations.append({"file": rel, "line": str(lineno), "match": name, "kind": "literal_brand"})

    return {"passed": len(violations) == 0, "violations": violations}
