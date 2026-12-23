r"""Module: voxelmesh.cli

Description: Command line interface.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import argparse
import json
import logging
import sys
from collections.abc import Sequence

from voxelmesh import api


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``voxelmesh run job.yaml [-o out.cgns]``; returns the exit code."""
    parser = argparse.ArgumentParser(prog="voxelmesh", description="Voxel mesh generator.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="mesh a YAML job and write the result")
    run.add_argument("job", help="YAML job file")
    run.add_argument("-o", "--output", help=".cgns, .h5 or .npz file, overrides output.cgns")
    run.add_argument("-v", "--verbose", action="store_true", help="log progress")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s"
    )
    try:
        job = api.load_job(args.job)
        if not (args.output or job.output.cgns):
            raise ValueError("no output file: set output.cgns or pass -o")
        result = api.run(job)
        target = api.export(result, args.output)
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1
    sys.stdout.write(json.dumps(result.statistics, indent=2) + "\n")
    sys.stdout.write(f"wrote {target}\n")
    return 0
