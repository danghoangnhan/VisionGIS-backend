#!/usr/bin/env python3
"""CLI wrapper for HuggingFace model export.

Usage:
    python scripts/export_huggingface.py --model facebook/detr-resnet-50
    python scripts/export_huggingface.py --model giswqs/whu-building-unetplusplus-efficientnet-b4
    python scripts/export_huggingface.py --all-giswqs
"""

import os
import sys

if __name__ == "__main__":
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from visiongis_backend.exporters_huggingface import cli_main

if __name__ == "__main__":
    cli_main()
