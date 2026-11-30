"""Convert the published FONDUE_LT archive to an offline tensor-only checkpoint."""

import hashlib
import os
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from typing import Annotated
from zipfile import ZipFile

import typer
from restoration_common.cli import application, asset_root


app = application()


@app.command()
def prepare(
    archive: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, help="Zenodo 11403900 model_checkpoints.zip.")
    ],
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="New tensor-only checkpoint.")
    ] = None,
):
    """Verify the published archive and extract FONDUE_LT weights on CPU."""
    import torch

    dest = (output or asset_root() / "fondue/FONDUE_LT.weights.pt").expanduser()
    if dest.exists() or dest.is_symlink():
        raise typer.BadParameter(f"Output exists: {dest}")
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != "6c0d74ca259996ddc111eaee0917aaff":
            raise typer.BadParameter("FONDUE archive does not match the published checksum")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        source, converted = Path(tmp) / "legacy.pt", Path(tmp) / "tensor.pt"
        with (
            ZipFile(archive) as package,
            package.open("model_checkpoints/FONDUE_LT.pt") as src,
            source.open("wb") as dst,
        ):
            copyfileobj(src, dst)
        allowed = {"builtins.getattr", "torch.optim.lr_scheduler.OneCycleLR"}
        if set(torch.serialization.get_unsafe_globals_in_checkpoint(source)) - allowed:
            raise typer.BadParameter("Unexpected checkpoint globals")
        with torch.serialization.safe_globals([getattr, torch.optim.lr_scheduler.OneCycleLR]):
            state = torch.load(source, map_location="cpu", weights_only=True)["state_dict"]
        if not state or not all(
            isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in state.items()
        ):
            raise typer.BadParameter("Checkpoint must contain named tensors")
        torch.save({"state_dict": dict(state)}, converted)
        check = torch.load(converted, map_location="cpu", weights_only=True)["state_dict"]
        if state.keys() != check.keys() or not all(torch.equal(v, check[k]) for k, v in state.items()):
            raise ValueError("Converted weights differ from the published tensors")
        os.link(converted, dest)
    typer.echo(dest)
