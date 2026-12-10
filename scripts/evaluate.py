"""Convenience wrapper; supports the same options as pbv evaluate."""

import typer

from playbookvision.cli import evaluate

if __name__ == "__main__":
    typer.run(evaluate)
