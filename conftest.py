"""Ensure the project root is importable so tests can `import simulator`, `import run_demo`, etc.

Placing conftest.py at the repo root makes pytest add this directory to sys.path
(prepend import mode), which keeps test imports working without an editable install.
"""
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
