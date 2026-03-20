#!/usr/bin/env python3
"""CLI wrapper for Roboflow RF-DETR model export.

Usage:
    python scripts/export_roboflow.py --model rf-detr-n
    python scripts/export_roboflow.py --all
    python scripts/export_roboflow.py --list
"""

import os
import sys

if __name__ == "__main__":
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from visiongis_backend.exporters_roboflow import cli_main

if __name__ == "__main__":
    cli_main()
