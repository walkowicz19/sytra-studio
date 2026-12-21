"""User-login entry point for the background agents."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sytra_runner.agent_runtime import main

if __name__ == "__main__":
    main()
