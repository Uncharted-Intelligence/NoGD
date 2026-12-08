#!/usr/bin/env python3
"""Expand a focused graph with explicit IDs from its verified full source graph.

Compatibility wrapper for `nogd graph-expand` (which also resolves @aliases).
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nogd.cli import main  # noqa: E402

if __name__ == '__main__':
    sys.exit(main(['graph-expand'] + sys.argv[1:]) or 0)
