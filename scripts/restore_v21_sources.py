"""Restore missing source files using exact SHA-256 hashes in FREEZE.json.

Dry-run by default. Never overwrite existing mismatched files, and never
modify the frozen dataset. Use --source for local extracted audit/worktrees.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = {"src/model_data_v21.py", "tests/test_v21.py"}
FREEZE = Path("data/processed/lifecycle_v2_1/FREEZE.json")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_relative(value):
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError(f"Invalid source manifest path: {value}")
    return relative


def candidates(roots, wanted):
    by_name = {}
    for relative in wanted:
        by_name.setdefault(Path(relative).name, []).append(relative)
    found = {relative: [] for relative in wanted}
    for root in roots:
        if not root.is_dir():
            print(f"Source directory unavailable: {root}")
            continue
        for directory, dirs, names in os.walk(root):
            dirs[:] = [d for d in dirs if d not in {".git", ".venv", "venv", "__pycache__", "node_modules"}]
            for name in set(names).intersection(by_name):
                path = Path(directory) / name
                for relative in by_name[name]:
                    parts = Path(relative).parts
                    if path.parts[-len(parts):] == parts:
                        found[relative].append(path)
    return found


def restore(repo, roots, apply=False, strict=False):
    freeze = json.loads((repo / FREEZE).read_text(encoding="utf-8"))
    if freeze.get("status") != "READY_FOR_CONTROLLED_BENCHMARK":
        raise ValueError("Unexpected freeze status")
    hashes = freeze["source_files"]
    if not REQUIRED.issubset(hashes):
        raise ValueError("Required audited sources missing from manifest")
    missing = {rel: expected for rel, expected in hashes.items()
               if not (repo / checked_relative(rel)).is_file()}
    found = candidates(roots, missing)
    status = {}
    for rel, expected in sorted(hashes.items()):
        destination = repo / checked_relative(rel)
        if destination.is_file():
            state = "verified" if digest(destination) == expected else "existing_mismatch"
        else:
            exact = next((p for p in found[rel] if digest(p) == expected), None)
            if exact is None:
                state = "missing"
            elif apply:
                destination.parent.mkdir(parents=True, exist_ok=True)
                with destination.open("xb") as handle:
                    handle.write(exact.read_bytes())
                if digest(destination) != expected:
                    raise ValueError(f"Restored bytes differ: {rel}")
                state = "verified"
            else:
                state = "available_to_restore"
        status[rel] = state
        if state != "verified":
            print(f"{state:22} {rel}")
    print(f"Verified {sum(v == 'verified' for v in status.values())}/{len(status)} frozen source hashes")
    gate = set(hashes) if strict else REQUIRED
    failed = sorted(rel for rel in gate if status[rel] != "verified")
    if failed:
        print("Source gate not ready:", ", ".join(failed))
        return 1
    print("Required loader/test source hashes verified; run audit tests and P0 benchmark next.")
    if any(v != "verified" for v in status.values()):
        print("Other source differences remain; full raw-data regeneration provenance is not verified.")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", type=Path, default=[])
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--strict", action="store_true", help="Require every frozen source hash")
    args = parser.parse_args()
    return restore(args.repo.resolve(), [p.resolve() for p in args.source], args.apply, args.strict)


if __name__ == "__main__":
    raise SystemExit(main())
