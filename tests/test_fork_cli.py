from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import nibabel as nib
import numpy as np
from typer.testing import CliRunner

from fondue_inference.cli import app
from fondue_inference.weights import app as prepare


class CommandTests(unittest.TestCase):
    def test_dry_run_requires_weights_and_preserves_input_grid(self):
        with TemporaryDirectory() as root:
            src = Path(root) / "anat.nii"
            dest = Path(root) / "out" / "denoised.nii.gz"
            weights = Path(root) / "weights.pt"
            nib.save(nib.Nifti1Image(np.arange(64, dtype=np.float32).reshape(4, 4, 4), np.eye(4)), src)
            args = ["-i", str(src), "-o", str(dest), "--weights", str(weights), "--dry-run"]
            result = CliRunner().invoke(app, args)
            self.assertNotEqual(result.exit_code, 0)
            self.assertIn("Missing FONDUE weights", result.output)
            weights.write_bytes(b"preflight only")
            result = CliRunner().invoke(app, args)
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertIn("--intensity_range_mode 2", result.output)
            self.assertFalse(dest.exists())

    def test_mismatched_archive_never_publishes_a_checkpoint(self):
        with TemporaryDirectory() as root:
            archive, output = Path(root) / "unknown.zip", Path(root) / "weights.pt"
            archive.write_bytes(b"not the published archive")
            result = CliRunner().invoke(prepare, [str(archive), "-o", str(output)])
            self.assertNotEqual(result.exit_code, 0)
            self.assertIn("checksum", result.output)
            self.assertFalse(output.exists())
