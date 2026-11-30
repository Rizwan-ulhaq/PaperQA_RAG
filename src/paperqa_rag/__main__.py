"""Entry point for ``python -m paperqa_rag``."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
