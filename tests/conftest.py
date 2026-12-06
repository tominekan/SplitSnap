"""Shared test setup: put src/ and src/demo/ on the import path, like the scripts and notebooks do."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT / "src", ROOT / "src" / "demo"):
    sys.path.insert(0, str(p))
