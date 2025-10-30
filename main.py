#!/usr/bin/env python3
"""Minimal entrypoint: keep argparse here and call into recording.run()."""
from __future__ import annotations

import argparse
import sys

from util import check_sdk
import recording


def parse_args():
    p = argparse.ArgumentParser(description="Connect to Metavision event camera and a day camera.")
    p.add_argument("--event-uri", help="Event camera URI/path or device id (optional)")
    p.add_argument("--video", default="/dev/video2", help="Day camera device (default /dev/video2)")
    p.add_argument("--recording-time", type=int, default=recording.RECORDING_TIME,
                   help=f"How many seconds to display both cameras when connected (default {recording.RECORDING_TIME})")
    p.add_argument("--no-record", dest="record", action="store_false", help="Disable recording (enabled by default)")
    p.add_argument("--out-dir", default="./recordings", help="Directory to store recordings (default ./recordings)")
    p.add_argument("--check-sdk", action="store_true", help="Check SDK prerequisites and exit")
    return p.parse_args()


def main():
    args = parse_args()

    if args.check_sdk:
        results = check_sdk(args.video)
        sys.exit(0 if all(results.values()) else 1)

    # Delegate behavior to recording.run and return its exit code
    rc = recording.run(args.event_uri, args.video, args.recording_time, args.record, args.out_dir)
    sys.exit(rc)


if __name__ == "__main__":
    main()
