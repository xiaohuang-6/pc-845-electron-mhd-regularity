"""Shared runtime guard refusing Python optimization modes (-O / PYTHONOPTIMIZE)."""
from __future__ import annotations

import os
import sys


def refuse_optimized() -> None:
    """Exit with literal status 2 if Python optimization is enabled."""
    opt_env = os.environ.get("PYTHONOPTIMIZE", "")
    opt_flag = getattr(sys.flags, "optimize", 0)
    if (not __debug__) or opt_flag != 0 or (opt_env not in ("", "0")):
        sys.stderr.write(
            f"ERROR: optimized execution refused "
            f"(__debug__={__debug__}, optimize={opt_flag}, PYTHONOPTIMIZE={opt_env!r})\n"
        )
        raise SystemExit(2)


if __name__ == "__main__":
    refuse_optimized()
