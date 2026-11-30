"""Run the upstream backend with private, process-local imports."""

from pathlib import Path
import runpy
import sys


if __name__ == "__main__":
    root = Path(__file__).parent
    sys.path.insert(0, str(root))
    runpy.run_path(str(root / "fondue_eval_simpleitk.py"), run_name="__main__")
