"""Train the 27-landmark court model: python scripts/train_court.py --help."""

from pathlib import Path

import typer


def main(
    data: Path = Path("configs/playbookvision/court_dataset.yaml"),
    model: str = "yolo11n-pose.pt",
    epochs: int = 100,
    image_size: int = 1280,
    batch: int = 4,
    device: str = "cpu",
    project: Path = Path("runs/court_training"),
):
    from ultralytics import YOLO

    YOLO(model).train(
        data=str(data.resolve()),
        epochs=epochs,
        imgsz=image_size,
        batch=batch,
        device=device,
        project=str(project),
        name="court",
        seed=0,
        # Camera geometry and landmark IDs must survive augmentation.
        fliplr=0.0,
        flipud=0.0,
        mosaic=0.0,
        mixup=0.0,
        degrees=0.0,
        perspective=0.0,
    )


if __name__ == "__main__":
    typer.run(main)
