"""Where the Python capri is: $CAPRI_PY, or the checkout beside this repository."""
import os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAPRI_PY = Path(os.environ.get("CAPRI_PY") or ROOT.parent / "capri")
if not (CAPRI_PY / "capri" / "grade.py").exists():
    sys.exit(f"{CAPRI_PY}: not the Python capri; set CAPRI_PY to its checkout")
sys.path.insert(0, str(CAPRI_PY))
