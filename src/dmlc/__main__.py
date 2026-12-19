"""CLI Entrypoint for running the DMLC end-to-end verification demo (`python3 -m dmlc`)."""

from .model import _run_smoke_demo

if __name__ == "__main__":
    _run_smoke_demo()
