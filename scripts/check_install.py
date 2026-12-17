"""Install MOOSE and verify a fresh prediction on the bundled chest CT."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile


ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "examples" / "ct" / "CT_CPTAC_SAR.nii.gz"
MODEL = "clin_ct_organs"


def install(pypi, quiet):
    env = ROOT / (".venv-agent-pypi" if pypi else ".venv-agent")
    log = sys.stderr if quiet else None
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        subprocess.run([sys.executable, "-m", "venv", env], check=True, stdout=log)
    pip = [python, "-m", "pip", "install"]
    subprocess.run([*pip, "--upgrade", "pip"], check=True, stdout=log)
    package = "."
    if pypi:
        import tomllib
        with (ROOT / "pyproject.toml").open("rb") as metadata:
            package = "moosez==" + tomllib.load(metadata)["project"]["version"]
    subprocess.run([*pip, package], cwd=ROOT, check=True, stdout=log)
    subprocess.run([python, "-m", "pip", "check"], check=True, stdout=log)
    return python


def check_result(output, expected_device):
    import numpy as np
    import SimpleITK as sitk

    info = json.loads((output / "MOOSE_information.json").read_text())
    device = info["accelerator"]
    if device not in ("cpu", "cuda", "mps") or (expected_device and device != expected_device):
        raise ValueError(f"Unexpected accelerator {device!r}, expected {expected_device or 'cpu, cuda or mps'}.")
    case = info["models"][MODEL]["cases"][SAMPLE.name.removesuffix(".nii.gz")]
    mask = Path(case["segmentation_file"])
    if mask.resolve().parent != output.resolve() or not mask.is_file():
        raise ValueError(f"Missing mask in the fresh output directory: {mask}")
    image = sitk.ReadImage(str(SAMPLE))
    result = sitk.ReadImage(str(mask))
    if not image.IsSameImageGeometryAs(result, 1e-4, 1e-5):
        raise ValueError("Mask dimensions, spacing, origin or orientation differ from the input CT.")

    labels = json.loads((output / "clin_CT_organs_organ_indices.json").read_text())["organ_indices"]
    values = sitk.GetArrayViewFromImage(result)
    ids = set(np.unique(values)) - {0}
    if not ids or values.dtype.kind not in "iu" or not ids.issubset(map(int, labels)):
        raise ValueError("Expected a nonempty integer mask with IDs from the organ dictionary.")
    return {
        "status": "pass", "version": info["tool_version"], "model": MODEL, "device": device,
        "size": list(image.GetSize()), "label_ids": sorted(map(int, ids)),
        "foreground_voxels": int(np.count_nonzero(values)),
    }


def run_sample(expected_device, quiet):
    cli = Path(sysconfig.get_path("scripts")) / ("moosez.exe" if os.name == "nt" else "moosez")
    if not cli.is_file():
        raise ValueError(f"No installed moosez command at {cli}. Run without --current-env to install.")
    with tempfile.TemporaryDirectory(prefix="moose-check-") as directory:
        output = Path(directory) / "results"
        subprocess.run([cli, "-i", SAMPLE, "-o", output, "-m", MODEL], cwd=directory,
                       stdout=sys.stderr if quiet else None, check=True)
        return check_result(output, expected_device)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--current-env", action="store_true", help="Test the current environment without installing.")
    source.add_argument("--pypi", action="store_true", help="Install this version from PyPI in .venv-agent-pypi.")
    parser.add_argument("--json", action="store_true", help="Write one JSON result to stdout. Send progress to stderr.")
    parser.add_argument("--expect-device", choices=("cpu", "cuda", "mps"), help="Fail if MOOSE uses a different device.")
    args = parser.parse_args()
    try:
        if sys.version_info < (3, 11):
            raise ValueError("Use Python 3.11–3.14 for the installation check.")
        if not args.current_env:
            python = install(args.pypi, args.json)
            # Let the installed interpreter own stdout and the exit code.
            flags = [arg for arg in sys.argv[1:] if arg != "--pypi"]
            return subprocess.run([python, "-I", __file__, "--current-env", *flags]).returncode
        result = run_sample(args.expect_device, args.json)
    except (OSError, ValueError, RuntimeError, KeyError, ImportError, subprocess.CalledProcessError) as exc:
        if args.json:
            print(json.dumps({"status": "fail", "error": str(exc)}))
        else:
            print(f"FAIL {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result))
    else:
        print(f"PASS {MODEL} | {result['device']} | {tuple(result['size'])} | "
              f"{len(result['label_ids'])} labels | {result['foreground_voxels']} foreground voxels")
    return 0


if __name__ == "__main__":
    sys.exit(main())
