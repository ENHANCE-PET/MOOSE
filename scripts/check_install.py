"""Install this checkout in .venv-agent and exercise the installed MOOSE CLI."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile


ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "examples" / "ct" / "CT_CPTAC_SAR.nii.gz"
MODEL = "clin_ct_organs"


def install():
    if not shutil.which("git"):
        sys.exit("Install Git first. requirements.txt pins nnU-Net to a Git commit.")
    env = ROOT / ".venv-agent"
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        subprocess.run([sys.executable, "-m", "venv", env], check=True)
    pip = [python, "-m", "pip", "install"]
    subprocess.run([*pip, "--upgrade", "pip"], check=True)
    subprocess.run([*pip, "-r", "requirements.txt", "."], cwd=ROOT, check=True)
    subprocess.run([python, "-m", "pip", "check"], check=True)
    # Use the same interpreter for both the CLI and the image checks.
    subprocess.run([python, "-I", __file__, "--current-env", *sys.argv[1:]], check=True)


def check_result(output, expected_device):
    import numpy as np
    import SimpleITK as sitk

    info = json.loads((output / "MOOSE_information.json").read_text())
    device = info["accelerator"]
    if device not in ("cpu", "cuda", "mps") or (expected_device and device != expected_device):
        sys.exit(f"Unexpected accelerator {device!r}, expected {expected_device or 'cpu, cuda or mps'}.")
    case = info["models"][MODEL]["cases"][SAMPLE.name.removesuffix(".nii.gz")]
    mask = Path(case["segmentation_file"])
    if mask.resolve().parent != output.resolve() or not mask.is_file():
        sys.exit(f"Missing mask in the fresh output directory: {mask}")
    image = sitk.ReadImage(str(SAMPLE))
    result = sitk.ReadImage(str(mask))
    if not image.IsSameImageGeometryAs(result, 1e-4, 1e-5):
        sys.exit("Mask dimensions, spacing, origin or orientation differ from the input CT.")

    labels = json.loads((output / "clin_CT_organs_organ_indices.json").read_text())["organ_indices"]
    values = sitk.GetArrayViewFromImage(result)
    ids = set(np.unique(values)) - {0}
    if not ids or values.dtype.kind not in "iu" or not ids.issubset(map(int, labels)):
        sys.exit("Expected a nonempty integer mask with IDs from the organ dictionary.")
    print(f"PASS {MODEL} | {device} | {image.GetSize()} | {len(ids)} labels | "
          f"{np.count_nonzero(values)} foreground voxels")


def main():
    if sys.version_info < (3, 11):
        sys.exit("Run this script with Python 3.11 or newer.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current-env", action="store_true", help="Test the current environment without installing.")
    parser.add_argument("--expect-device", choices=("cpu", "cuda", "mps"), help="Fail if MOOSE uses a different device.")
    args = parser.parse_args()
    if not args.current_env:
        install()
        return
    cli = Path(sysconfig.get_path("scripts")) / ("moosez.exe" if os.name == "nt" else "moosez")
    if not cli.is_file():
        sys.exit(f"No installed moosez command at {cli}. Run without --current-env to install.")
    with tempfile.TemporaryDirectory(prefix="moose-check-") as directory:
        output = Path(directory) / "results"
        subprocess.run([cli, "-i", SAMPLE, "-o", output, "-m", MODEL], cwd=ROOT, check=True)
        check_result(output, args.expect_device)


if __name__ == "__main__":
    main()
