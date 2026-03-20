#!/usr/bin/env python3
"""CLI wrapper for model downloading.

Usage:
    python scripts/download_model.py --list
    python scripts/download_model.py --list --source huggingface
    python scripts/download_model.py yolov8n
    python scripts/download_model.py giswqs/whu-building-unetplusplus-efficientnet-b4
"""

import os
import sys

if __name__ == "__main__":
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from visiongis_backend.downloaders import cli_main

if __name__ == "__main__":
    cli_main()
