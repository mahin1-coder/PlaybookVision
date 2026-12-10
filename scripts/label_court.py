"""Convenience wrapper; supports the same options as pbv label."""

import typer

from playbookvision.cli import label

if __name__ == "__main__":
    typer.run(label)
