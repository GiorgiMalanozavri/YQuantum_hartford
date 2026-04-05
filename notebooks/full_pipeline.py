"""
Thin wrapper around the main pipeline so the notebook helper and the script
stay in sync.
"""

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from portfolio_qaoa import main


if __name__ == "__main__":
    main()
