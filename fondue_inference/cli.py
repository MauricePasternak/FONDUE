from pathlib import Path
from typing import Annotated

import typer
from restoration_common.cli import (
    Batch,
    DryRun,
    GPU,
    Input,
    Mask,
    Output,
    Radius,
    Threads,
    application,
    asset_root,
)
from restoration_common.grid import affine_mm
from restoration_common.runner import restore


app = application()


@app.command()
def fondue_denoise(
    input: Input,
    output_dir: Output,
    batch_size: Batch = 1,
    threads: Threads = 4,
    gpu_id: GPU = 0,
    weights: Annotated[
        Path | None,
        typer.Option(help="Converted FONDUE_LT.weights.pt file.", rich_help_panel="Input / output"),
    ] = None,
    output_mask: Mask = None,
    mask_dilate_mm: Radius = 0,
    dry_run: DryRun = False,
):
    """Denoise one anatomical MRI on its native grid using FONDUE_LT."""

    def backend(source, output):
        path = (weights or asset_root() / "fondue/FONDUE_LT.weights.pt").expanduser().resolve()
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing FONDUE weights: {path}. Use fondue-prepare-weights or --weights.")
        return [
            "fondue_inference.worker",
            "--in_name",
            source,
            "--out_name",
            output,
            "--name",
            "FONDUE_LT",
            "--model_path",
            path,
            "--batch_size",
            batch_size,
            "--intensity_range_mode",
            2,
        ]

    restore(
        input,
        output_dir,
        suffix="fondue",
        expected_grid=lambda image: (image.shape, affine_mm(image)),
        backend=backend,
        gpu_id=gpu_id,
        threads=threads,
        output_mask=output_mask,
        mask_dilate_mm=mask_dilate_mm,
        dry_run=dry_run,
    )
