from pathlib import Path
import sys

ENGINE_DIR = Path(__file__).resolve().parent / "tide_engine"
sys.path.insert(0, str(ENGINE_DIR))

from runner import main

if __name__ == "__main__":
    main()