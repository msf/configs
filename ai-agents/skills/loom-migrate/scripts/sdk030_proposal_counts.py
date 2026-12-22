"""The 0.2.0 -> 0.3.0 program migration of a generated speculative package (the kit's draft/proposal_counts.py)."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "loom-port-llm", "starter", "draft"))
from proposal_counts import COUNT, EMITTED, migrate  # noqa: E402,F401

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    migrate(parser.parse_args().package)
