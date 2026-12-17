# Install and verify MOOSE

Run these commands from the repository root with Python 3.11–3.14. Python 3.13 matches Docker. On Windows, use `py -3.13` in place of `python3` if Python 3.13 is installed. The first run needs internet access and downloads dependencies and the organ model (about 0.5 GB for the weights).

## Choose one check

| Goal | Command | Environment |
| --- | --- | --- |
| Test the release users get from PyPI | `python3 scripts/check_install.py --pypi --json` | `.venv-agent-pypi` |
| Develop or test this checkout | `python3 scripts/check_install.py --json` | `.venv-agent` |
| Check an installed CLI without reinstalling | `python scripts/check_install.py --current-env --json` | Current Python interpreter |

The installer creates or reuses its own environment. Use a fresh environment if you tried the streaming preview. Its nnU-Net build may report the same version as the published wheel. To reuse weights, set `MOOSE_MODELS_DIR` to the directory containing the `Dataset…` folders **before** running the check. [Cache setup](UPGRADING.md#reuse-model-weights).

The check runs the installed CLI on the bundled public chest CT in a temporary directory. It verifies the recorded output, image dimensions, spacing, origin, orientation, nonempty foreground and valid integer label IDs. The temporary prediction is discarded.

- **Success** requires exit code 0 and `"status": "pass"`. Report the version, model, selected device, image size and foreground count. The JSON also includes the label IDs. Progress goes to stderr. Omit `--json` for a human-readable `PASS` line.
- **Failure** returns a nonzero exit code. Check the JSON error and stderr. Do not treat log text or an old output file as a successful run.
- **Device requirements** can be checked with `--expect-device cuda`, `--expect-device mps` or `--expect-device cpu`. This checks the selected device without forcing it.

## Run a scan and keep the result

After the PyPI check, use that environment’s CLI. Use a fresh output directory for each run. On Windows the executable is `.\.venv-agent-pypi\Scripts\moosez.exe`.

```sh
.venv-agent-pypi/bin/moosez -i examples/ct/CT_CPTAC_SAR.nii.gz -o results -m clin_ct_organs
```

For other inputs, choose the [model](MODELS.md) explicitly and follow the [NIfTI or DICOM instructions](USAGE.md). Check `MOOSE_information.json` for the expected cases, accelerator and saved mask paths. Use the label dictionary written by that model. A successful smoke test verifies installation only. See the [integration checks](docs/upgrading.rst) for laterality and DICOM SEG.

For Linux CUDA, also verify a batch of at least five distinct scans before deployment. This exercises the automatic compilation decision that the single-scan check skips. MOOSE 4.0.1 skips automatic compilation when build tools are missing. [GPU batch FAQ](FAQ.md#can-i-run-large-batches-on-an-nvidia-gpu).

## Test code changes

Rerun the checkout check after editing the package. Run tests with that same environment. On Windows use `.\.venv-agent\Scripts\python.exe`.

```sh
.venv-agent/bin/python -m pip install pytest
.venv-agent/bin/python -m pytest -q tests
```
