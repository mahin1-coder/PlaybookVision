"""Create a no-weights smoke demo with real ByteTrack, clustering, and rendering."""

from pathlib import Path

import typer

from playbookvision.synthetic import create_synthetic_run


def main(
    out: Path = Path("runs/synthetic"),
    width: int = 1920,
    height: int = 1080,
    data: Path = Path("data"),
):
    ctx = create_synthetic_run(out, width, height, data)
    print(f"Synthetic demo: {ctx.path('demo.mp4')}")


if __name__ == "__main__":
    typer.run(main)
