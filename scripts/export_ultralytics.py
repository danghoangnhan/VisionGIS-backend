#!/usr/bin/env python3
"""CLI wrapper for Ultralytics model export.

Usage:
    python scripts/export_ultralytics.py --model yolov8n
    python scripts/export_ultralytics.py --model yolo11n-seg --imgsz 1024
    python scripts/export_ultralytics.py --all
"""

import os
import sys

if __name__ == "__main__":
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from visiongis_backend.exporters_ultralytics import cli_main

if __name__ == "__main__":
    cli_main()
