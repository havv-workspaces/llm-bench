"""Command line entry point (placeholder until M2)."""

from __future__ import annotations

import sys

from llm_bench import __version__


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args and args[0] in ("-V", "--version"):
        print(f"llm-bench {__version__}")
        return 0
    print("llm-bench: not implemented yet (schema only)", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
