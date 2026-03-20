#!/usr/bin/env python3
"""CLI wrapper for one-command model setup.

Usage:
    python scripts/setup_model.py yolov8n
    python scripts/setup_model.py giswqs/whu-building-unetplusplus-efficientnet-b4
    python scripts/setup_model.py --all-ultralytics
    python scripts/setup_model.py --list
"""

import os
import sys

if __name__ == "__main__":
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from visiongis_backend.orchestrator import cli_main

if __name__ == "__main__":
    cli_main()
