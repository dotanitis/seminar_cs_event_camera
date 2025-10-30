#!/usr/bin/env python3
"""
convert_day_to_gray.py

Convert .mp4 files to grayscale using ffmpeg.

Usage:
  python convert_day_to_gray.py <path1> [<path2> ...]

Each path may be a single .mp4 file or a directory. If a directory is given,
by default the script will convert each .mp4 file in that directory (non-recursive).
Use --recursive to process subdirectories as well.

Requirements:
  - ffmpeg must be installed and available on PATH.

The output file for an input like "video.mp4" will be "video_gray.mp4" in the same
directory. Files already ending with "_gray.mp4" are skipped to avoid double conversion.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List, Tuple


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def convert_file(input_path: Path, output_path: Path, overwrite: bool = False) -> Tuple[bool, str]:
    """Run ffmpeg to convert input_path to grayscale into output_path.

    Returns (success, message)
    """
    if not ffmpeg_available():
        return False, "ffmpeg not found on PATH"

    if output_path.exists() and not overwrite:
        return False, "output exists (use --overwrite to replace)"

    # Use -n (no clobber) when not overwriting, -y (clobber) when overwriting
    overwrite_flag = "-y" if overwrite else "-n"

    # Use hue filter to desaturate (safer for color spaces) and ensure a widely
    # compatible pixel format with -pix_fmt yuv420p. This keeps three channels
    # but with zero saturation which most players will display correctly.
    cmd = [
        "ffmpeg",
        "-hide_banner",
        overwrite_flag,
        "-i",
        str(input_path),
        "-vf",
        "hue=s=0",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "copy",
        str(output_path),
    ]

    try:
        completed = subprocess.run(cmd, capture_output=True, text=True)
    except Exception as e:
        return False, f"failed to run ffmpeg: {e}"

    if completed.returncode != 0:
        # Return ffmpeg stderr for diagnostics
        msg = completed.stderr.strip() or completed.stdout.strip() or f"ffmpeg exited {completed.returncode}"
        return False, msg

    return True, "converted"


def find_mp4_files_in_dir(directory: Path, recursive: bool = False) -> List[Path]:
    if recursive:
        return [p for p in directory.rglob("*.mp4") if p.is_file()]
    else:
        return [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == ".mp4"]


def make_output_path(input_path: Path) -> Path:
    # Append _gray before the extension
    stem = input_path.stem
    # If filename already ends with _gray, still append to avoid collision? Skip earlier instead
    new_name = f"{stem}_gray{input_path.suffix}"
    return input_path.with_name(new_name)


def process_paths(paths: Iterable[Path], recursive: bool = False, overwrite: bool = False) -> None:
    converted = 0
    skipped = 0
    failed = 0
    errors: List[Tuple[Path, str]] = []

    for p in paths:
        if not p.exists():
            print(f"Path not found: {p}")
            skipped += 1
            continue

        if p.is_file():
            files = [p]
        else:
            files = find_mp4_files_in_dir(p, recursive=recursive)

        for f in files:
            # Skip files that don't end with .mp4
            if f.suffix.lower() != ".mp4":
                print(f"Skipping non-mp4 file: {f}")
                skipped += 1
                continue

            if f.name.lower().endswith("_gray.mp4"):
                print(f"Skipping already-gray file: {f}")
                skipped += 1
                continue

            out = make_output_path(f)
            success, msg = convert_file(f, out, overwrite=overwrite)
            if success:
                print(f"Converted: {f} -> {out}")
                converted += 1
            else:
                print(f"Failed: {f} -> {out}: {msg}")
                failed += 1
                errors.append((f, msg))

    print("\nSummary:")
    print(f"  converted: {converted}")
    print(f"  skipped:   {skipped}")
    print(f"  failed:    {failed}")

    if errors:
        print("\nErrors:")
        for ef, em in errors:
            print(f"  {ef}: {em}")


def parse_args(argv: List[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert .mp4 files to grayscale using ffmpeg."
    )
    parser.add_argument("paths", nargs="+", help="File(s) or directory(ies) to process")
    parser.add_argument("--recursive", "-r", action="store_true", help="Process directories recursively")
    parser.add_argument("--overwrite", "-o", action="store_true", help="Overwrite existing _gray.mp4 files")
    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    argv = list(argv) if argv is not None else None
    args = parse_args(argv)

    if not ffmpeg_available():
        print("ffmpeg is required but was not found on PATH. Please install ffmpeg and try again.")
        return 2

    paths = [Path(p) for p in args.paths]
    process_paths(paths, recursive=args.recursive, overwrite=args.overwrite)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
