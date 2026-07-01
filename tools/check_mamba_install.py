#!/usr/bin/env python3
"""Validate that the OpenGVLab VideoMamba Mamba fork is installed."""

import inspect
import sys


def main() -> int:
    try:
        from mamba_ssm.modules.mamba_simple import Mamba
    except Exception as exc:  # pragma: no cover
        print(f"ERROR: could not import mamba_ssm.modules.mamba_simple.Mamba: {exc}", file=sys.stderr)
        print("Run: bash scripts/install_videomamba_mamba.sh", file=sys.stderr)
        return 1

    signature = inspect.signature(Mamba.__init__)
    if "bimamba" not in signature.parameters:
        print("ERROR: installed mamba_ssm does not support Mamba(..., bimamba=...).", file=sys.stderr)
        print("Run: bash scripts/install_videomamba_mamba.sh", file=sys.stderr)
        return 1

    print("OK: OpenGVLab VideoMamba Mamba fork detected; bimamba is available.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
