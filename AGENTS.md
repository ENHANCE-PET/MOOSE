# Installing and testing MOOSE

Run commands from the repository root. Use Python 3.11 or newer and internet access for the first install. In Windows PowerShell, use `py` in place of `python3`.

## Test this checkout

```sh
python3 scripts/check_install.py
```

This creates or reuses `.venv-agent` and installs this checkout with `python -m pip install .`. The package pins the same nnU-Net release as the PyPI wheel. Use a fresh environment if you tested the Git preview, since its nnU-Net build can report the same version as the release. The first run downloads the organ model (about 0.5 GB). To reuse weights, set `MOOSE_MODELS_DIR` to the directory containing the `Dataset…` folders before starting. See [cache setup](UPGRADING.md#reuse-model-weights).

The check runs the installed `moosez` command on the bundled chest CT. It verifies the recorded output, image geometry, foreground and label IDs in a fresh temporary directory. Report the exit status and the `PASS` line. For an integration test that requires a particular device, add `--expect-device cuda`, `--expect-device mps` or `--expect-device cpu`. This checks device selection without forcing it.

## Repeat checks

- After editing the package, rerun the install command above to rebuild it.
- To test an existing installation without reinstalling, run `python scripts/check_install.py --current-env` with its Python interpreter.
- To run the repository tests in the agent environment, use the commands below. On Windows, use `.\.venv-agent\Scripts\python.exe` as the interpreter.

```sh
.venv-agent/bin/python -m pip install pytest
.venv-agent/bin/python -m pytest -q tests
```

The chest CT checks the installation. For left/right orientation, DICOM exports and changes to downstream integrations, use the [migration checks](docs/upgrading.rst).
