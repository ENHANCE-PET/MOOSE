# Upgrading to 4.0.1

## From 4.0.0

[Update with uv, pip or Docker](README.md#upgrade-to-401). Keep your existing model cache. This patch preserves NIfTI spatial transforms on matching grids and skips automatic CUDA compilation when required build tools are missing. No model weights changed. Test a known case in a fresh output folder and check `tool_version` in `MOOSE_information.json`. If you run a service, [check your integration](#integration-checklist).

## From 3.2.2 or the streaming preview

1. **Check earlier results** from `clin_ct_lungs`, `clin_ct_fast_cardiac`, `clin_ct_ALPACA` and `clin_ct_PUMA`. These models could receive images with left and right reversed. Rerun affected scans from the original images. Renaming lobes cannot restore missing boundaries.
2. **Keep the old environment and [save its model cache](#reuse-model-weights).** Install 4.0.1 with [Python 3.11–3.14](README.md#install-with-python) in a fresh environment or [pull the versioned Docker image](DOCKER.md#run-with-docker). Connect your cache before the first prediction. Use a fresh environment even if you tried the preview. Its Git build of nnU-Net can also report 2.9.0.
3. **Record the build.** Run `uv pip show moosez nnunetv2` or `python -m pip show moosez nnunetv2` and check for MOOSE 4.0.1 and nnU-Net 2.9.0. For Docker, record the digest of `lalithshiyam/moosez:4.0.1`.
4. **Compare known cases in a fresh output folder.** Streaming resamples scores before choosing a label. Boundaries and measured volumes can change even for other models. Check laterality on a known reference case in your own workflow.

## Integration checklist

| If your software… | Before switching |
| --- | --- |
| Reads `*_organ_indices.json` or exports DICOM SEG | Update readers of `SNOMED.ID` and `SNOMED.name`. Read the new code sequences **and** side modifiers. Mask value 0 remains background even when absent from the dictionary. |
| Uses its own label mapping | Check the model and label IDs, then compare the source image, mask and final viewer overlay in patient coordinates. |
| Runs CLI batches | Select a model explicitly with `-m`. Keep `-d` for subject folders and CSVs. Check exit status and per-case outputs. A failed batch can leave successful masks on disk. |
| Calls Python | Keep `from moosez import moose`. Replace imports from removed internal modules such as `moosez.workflows` and `moosez.predict`. |

**[Read the migration guide](docs/upgrading.rst)** for before-and-after JSON, output paths, model ordering and a test plan. See the [full changelog](CHANGELOG.md) for all changes.

**Adding CT Anatomy?** [Deploy `clin_ct_anatomy` alongside your existing jobs](DOCKER.md#add-the-127-label-anatomy-model-to-an-existing-cache). Its 127 structures use their own label IDs. For example, the right middle lobe is 33 in anatomy and 4 in lungs. Check a known case in your viewer, including the statistics for each model.

## Reuse model weights

All 25 model names from 3.2.2 keep their download locations and dataset folder names. MOOSE loads matching cached weights and downloads missing models on first use. Some models also load a second model to locate a region of interest. The new `clin_ct_anatomy` checkpoint downloads separately when you select it.

1. In your **old** Python environment, outside any source checkout, locate the cache before removing that environment.

   ```sh
   python -c "from moosez.system import MODELS_DIRECTORY_PATH; print(MODELS_DIRECTORY_PATH)"
   ```

2. Keep the entire `nnunet_trained_models` directory, including each `Dataset…` folder and its `model_version.json`. If the cache lives inside the old environment, copy it to a persistent location first. For older models, a missing or mismatched version file can cause MOOSE to replace the dataset folder.

3. Point the **new** environment at the directory that directly contains those `Dataset…` folders. Set the variable before starting MOOSE. Save it in your shell profile or service configuration to reuse it across sessions.

   ```sh
   # Linux or macOS
   export MOOSE_MODELS_DIR="$HOME/models/nnunet_trained_models"
   ```

   ```powershell
   # Windows PowerShell
   $env:MOOSE_MODELS_DIR = "$HOME\models\nnunet_trained_models"
   ```

For the examples above, Python reads `…/models/nnunet_trained_models` and Docker mounts its parent `…/models` at `/usr/local/models`. You can prefetch a model with `moosez -md clin_ct_organs` in the configured cache. The download includes any models needed to locate a region of interest. [More cache and offline examples](docs/installation.rst).

[Back to the README](README.md)
