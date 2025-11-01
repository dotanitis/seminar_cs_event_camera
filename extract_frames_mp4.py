#!/usr/bin/env python3
"""extract_frames_mp4.py

Extract the first N frames from an input MP4 (or other video) and save them as PNGs.

Usage:
  python extract_frames_mp4.py input.mp4 [-n N] [--overwrite]

Saves files next to the input with names: <basename>__0.png, <basename>__1.png, ...
Default: N=1 (only the first frame).
"""

import argparse
import glob
import os
import sys
from typing import List, Optional

import cv2


def extract_first_n_frames(video_path: str, n: int = 1, overwrite: bool = True) -> int:
    """Extract up to n frames from video_path and save as PNG files next to the input file.

    Filenames: <basename>__<index>.png where index is 0-based.

    Returns the number of frames actually written.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Input video not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video file: {video_path}")

    base, _ = os.path.splitext(video_path)

    written = 0
    frame_idx = 0
    while written < n:
        ret, frame = cap.read()
        if not ret:
            # no more frames
            break

        out_path = f"{base}__{frame_idx}.png"
        if os.path.exists(out_path) and not overwrite:
            # skip writing, but still count as a frame consumed
            frame_idx += 1
            written += 1
            continue

        # write PNG (lossless)
        ok = cv2.imwrite(out_path, frame)
        if not ok:
            # writing failure: stop and return what we have
            break

        written += 1
        frame_idx += 1

    cap.release()
    return written


def parse_args(argv: Optional[list] = None):
    p = argparse.ArgumentParser(description="Extract first N frames from one or more videos into PNGs")
    p.add_argument(
        "videos",
        nargs="+",
        help="input video file(s) or glob pattern(s) (e.g. video/*.mp4)",
    )
    p.add_argument("-n", "--num", type=int, default=1, help="number of frames to extract (default: 1)")
    p.add_argument("--no-overwrite", dest="overwrite", action="store_false", help="do not overwrite existing output files")
    return p.parse_args(argv)


def main(argv: Optional[list] = None):
    args = parse_args(argv)

    # expand glob patterns and collect files
    input_patterns: List[str] = args.videos
    files: List[str] = []
    for pat in input_patterns:
        matched = glob.glob(pat)
        if matched:
            files.extend(sorted(matched))
        elif os.path.exists(pat):
            files.append(pat)
        else:
            print(f"Warning: pattern '{pat}' did not match any files and does not exist")

    if not files:
        print("No input files found. Provide at least one video file or a matching glob pattern.")
        sys.exit(2)

    n = max(0, args.num)
    overwrite = bool(args.overwrite)

    any_errors = False
    for video in files:
        try:
            written = extract_first_n_frames(video, n, overwrite=overwrite)
            print(f"{video}: Wrote {written} frame(s) to files with prefix '{os.path.splitext(video)[0]}__<index>.png'")
        except Exception as e:
            print(f"{video}: Error: {e}")
            any_errors = True

    if any_errors:
        sys.exit(2)


if __name__ == "__main__":
    main()
