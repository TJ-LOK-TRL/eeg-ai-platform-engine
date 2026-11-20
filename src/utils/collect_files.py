#!/usr/bin/env python3
"""
collect_files.py - Concatenate files from a folder into a single txt for LLM context.

Usage examples:
  python collect_files.py src/utils/quick_tests/ssc/step2/
  python collect_files.py src/utils/quick_tests/ssc/step2/ --pattern "*.py"
  python collect_files.py src/utils/quick_tests/ssc/step2/ --pattern "test*.py"
  python collect_files.py src/utils/quick_tests/ssc/step2/ --pattern "*.txt" -o context.txt
  python collect_files.py src/utils/quick_tests/ssc/step2/ --recursive
  python src/utils/collect_files.py src/utils/quick_tests/ssc/step2/ --pattern "*.py" -o context.txt
"""

import argparse
import fnmatch
import os
import sys
from pathlib import Path


DELIMITER_WIDTH = 60


def make_delimiter(filename: str, position: str) -> str:
    label = f"  {position}: {filename}  "
    dashes = "-" * ((DELIMITER_WIDTH - len(label)) // 2)
    return f"\n{dashes}{label}{dashes}\n"


def collect_files(folder: Path, pattern: str, recursive: bool) -> list[Path]:
    if recursive:
        all_files = sorted(folder.rglob("*"))
    else:
        all_files = sorted(folder.glob("*"))

    return [f for f in all_files if f.is_file() and fnmatch.fnmatch(f.name, pattern)]


def build_output(files: list[Path], base_folder: Path) -> str:
    if not files:
        return ""

    parts = []
    for file_path in files:
        # Show path relative to the target folder for clarity
        relative = file_path.relative_to(base_folder)

        parts.append(make_delimiter(str(relative), "START"))

        try:
            content = file_path.read_text(encoding="utf-8", errors="replace")
            parts.append(content)
        except Exception as e:
            parts.append(f"[ERROR reading file: {e}]")

        parts.append(make_delimiter(str(relative), "END"))

    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser(
        description="Concatenate files from a folder into a single txt for LLM context."
    )
    parser.add_argument(
        "folder",
        type=Path,
        help="Target folder containing the files.",
    )
    parser.add_argument(
        "--pattern", "-p",
        default="*",
        help="Glob pattern to filter files (default: '*'). Examples: '*.py', '*.txt', 'test*'.",
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=None,
        help="Output file path (default: '<folder_name>_context.txt' in current directory).",
    )
    parser.add_argument(
        "--recursive", "-r",
        action="store_true",
        help="Search files recursively inside subfolders.",
    )
    args = parser.parse_args()

    folder = args.folder.resolve()
    if not folder.exists():
        print(f"ERROR: Folder '{folder}' does not exist.", file=sys.stderr)
        sys.exit(1)
    if not folder.is_dir():
        print(f"ERROR: '{folder}' is not a directory.", file=sys.stderr)
        sys.exit(1)

    files = collect_files(folder, args.pattern, args.recursive)
    if not files:
        print(f"No files matched pattern '{args.pattern}' in '{folder}'.")
        sys.exit(0)

    output_path = args.output or Path(f"{folder.name}_context.txt")

    content = build_output(files, folder)
    output_path.write_text(content, encoding="utf-8")

    print(f"Collected {len(files)} file(s) -> '{output_path}'")
    for f in files:
        print(f"  {f.relative_to(folder)}")


if __name__ == "__main__":
    main()