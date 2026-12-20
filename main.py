#!/usr/bin/env python3
"""Command-line entry point for the nncompress toolkit.

This file is a thin wrapper around :func:`nncompress.cli.main` so that
``python main.py ...`` works from a fresh clone *without* installing the
package, while the ``nncompress`` console script installed by
``pip install -e .`` runs exactly the same code.

Usage:
    python main.py --help
    python main.py version
    python main.py env
"""

from __future__ import annotations

import sys

from nncompress.cli import main

if __name__ == "__main__":
    sys.exit(main())
