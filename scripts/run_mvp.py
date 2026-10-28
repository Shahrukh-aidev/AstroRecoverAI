#!/usr/bin/env python3
"""Convenience wrapper: runs the demo command from the repository root."""
import sys
from astrorecover.cli import main

if __name__ == "__main__":
    if len(sys.argv) == 1 or sys.argv[1] not in {"demo", "-h", "--help"}:
        sys.argv.insert(1, "demo")
    main()
