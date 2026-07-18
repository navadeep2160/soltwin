#!/usr/bin/env python3
"""
Dump entire SolTwin source code into a single text file.

Usage:
    python dump_project.py
"""

from pathlib import Path

ROOT = Path(".").resolve()
OUTPUT = ROOT / "soltwin_complete_code_dump.txt"

# Include only these source extensions
INCLUDE_EXT = {
    ".py",
    ".yaml",
    ".yml",
    ".toml",
    ".md",
}

# Skip these folders completely
SKIP_DIRS = {
    "__pycache__",
    ".git",
    ".pytest_cache",
    ".mypy_cache",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "store",
    "data",
    "notebooks",
    "logs",
    "checkpoints",
    "models",
    "graphs",
    "processed",
    "raw",
}

# Skip these files
SKIP_FILES = {
    "uv.lock",
    "soltwin_complete_code_dump.txt",
}

files = []

for path in ROOT.rglob("*"):
    if not path.is_file():
        continue

    if any(part in SKIP_DIRS for part in path.parts):
        continue

    if path.name in SKIP_FILES:
        continue

    if path.suffix.lower() not in INCLUDE_EXT:
        continue

    files.append(path)

files.sort()

with OUTPUT.open("w", encoding="utf-8") as out:
    out.write("=" * 100 + "\n")
    out.write("SOLTWIN COMPLETE SOURCE CODE DUMP\n")
    out.write("=" * 100 + "\n\n")

    for file in files:
        rel = file.relative_to(ROOT)

        out.write("\n")
        out.write("=" * 100 + "\n")
        out.write(f"FILE: {rel}\n")
        out.write("=" * 100 + "\n\n")

        try:
            text = file.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            text = file.read_text(encoding="latin-1")

        out.write(text)

        if not text.endswith("\n"):
            out.write("\n")

print(f"\nDone!")
print(f"Files dumped : {len(files)}")
print(f"Output file  : {OUTPUT}")