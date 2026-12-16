# MOOSE troubleshooting

These answers cover the streaming preview on `main`. Start with the [first run](README.md#install-with-python), [Docker instructions](DOCKER.md#run-with-docker) or [upgrade and integration guide](docs/upgrading.rst).

## What do I need to try MOOSE for the first time?

The [Python example](README.md#install-with-python) runs on **CPU and GPU**. You need Git, Python 3.11 or newer and internet access. Check `git --version` and `python3 --version` (Windows PowerShell uses `py --version`). The sample CT comes with the repository. The model downloads on first use.

If Git says the destination folder already exists, use a fresh parent folder or start in your existing up-to-date checkout and skip the clone and `cd` lines. If Python cannot create a virtual environment on Debian or Ubuntu, install the `python3-venv` package for your Python version.

## How do I check which device MOOSE used?

The CLI prints the device before prediction. Open `results/MOOSE_information.json` after the example and look for `accelerator`. MOOSE checks for NVIDIA CUDA (`cuda`), then Apple MPS (`mps`), then CPU (`cpu`).

If you expected a GPU, check what PyTorch detects in the same Python environment.

```sh
python -c "import torch; print('NVIDIA CUDA', torch.cuda.is_available()); print('Apple MPS', torch.backends.mps.is_available())"
```

In PowerShell, replace `python` with `.\.venv\Scripts\python.exe`.

- **NVIDIA GPU** — check the driver and install a [CUDA-enabled PyTorch build](https://pytorch.org/get-started/locally/) in the environment you use for MOOSE. For Docker, use the [GPU image and launch command](DOCKER.md#docker-on-nvidia-gpus) with `--gpus all`.
- **Apple silicon GPU** — use [native Python on macOS](README.md#macos-and-linux) for MPS.
- **CPU** — the same Python command runs on CPU when neither GPU backend is available. You can also use the [CPU Docker image](DOCKER.md#docker-on-cpu).

## How do I run MOOSE again tomorrow?

Open a terminal in the `MOOSE` folder. On macOS or Linux, run `source .venv/bin/activate` and then `moosez -h`. In PowerShell, run `.\.venv\Scripts\moosez.exe -h`. With Docker, reuse the image and the same model mount. You can now [run your own scan](USAGE.md#run-your-own-scans).

## Which build am I running?

Run `moosez -h`. The preview lists `-i` and `clin_ct_anatomy`. The published 3.2.2 CLI lacks both. Since the version string can be identical, record `git rev-parse HEAD` in the checkout used to build your environment. For Docker, record the image ID as well.

```sh
docker image inspect lalithshiyam/moosez:preview-fe4ca73 --format '{{.Id}}'
```

If a command still invokes an old installation, activate the intended environment and check which executable is on your path.

```sh
python -c "import shutil, sys; print(sys.executable, shutil.which('moosez'))"
```

## Why does pip say it cannot find nnunetv2 2.9.0?

The streaming preview uses a specific revision of nnU-Net from GitHub. A plain project install reads only the project dependencies and can miss the Git revision in `requirements.txt`. Use Git, Python 3.11 or newer, and the following command in the [MOOSE checkout](README.md#install-with-python).

```sh
python -m pip install -r requirements.txt .
```

The final dot installs MOOSE. If your system cannot reach GitHub, prepare the environment or [build a Docker image](DOCKER.md#run-with-docker) on a connected machine first.

## Do I need to download the models again?

Keep the 3.2.2 weights. MOOSE can reuse the same 25 model directories. A new virtual environment or container must be able to see the cache. Follow [the cache instructions](UPGRADING.md#reuse-model-weights) before deleting the old environment.

If a download starts unexpectedly, check the following.

- Python's `MOOSE_MODELS_DIR` points directly to the directory containing `Dataset…` folders.
- Docker mounts the parent of `nnunet_trained_models` at `/usr/local/models`.
- The model directory contains its original `model_version.json` and complete checkpoint files.
- A newly selected model such as `clin_ct_anatomy` or a required auxiliary model may need its own download.

The ENHANCE.PET training dataset is separate. You can run inference without downloading it.

## Why does nnU-Net report an old plans format?

Some existing models use an earlier nnU-Net configuration format. The streaming reader attempts to reconstruct the required settings. This warning alone does not require a new download. Check the exit status, output files and run log. If loading fails, keep the full model directory and report the model identifier, build commit and error message.

## I see three lobes on the left. What should I check?

The streaming preview corrects an orientation issue in `clin_ct_lungs`, `clin_ct_fast_cardiac`, `clin_ct_ALPACA` and `clin_ct_PUMA`. Reprocess the original images with the corrected build. Changing the label names alone cannot restore the lobe boundaries.

Check a known test case in patient coordinates. Compare the original mask with any DICOM SEG export and its display. If the results disagree, inspect the conversion and viewing paths. A converter reading `*_organ_indices.json` needs to handle the new SNOMED code sequences, including laterality modifiers.

## Does our DICOM integration need an update?

If your converter reads `SNOMED.ID` or `SNOMED.name`, update it before switching. Both upper lobes now use one property type code and separate left and right modifiers. Readers that only use the label name or supply their own codes can keep their mapping after checking it against the selected model. Compare a known case in the source image, mask, exported SEG and final viewer. See the [old and new JSON and deployment checklist](docs/upgrading.rst).

## Why did MOOSE skip my subject or report an input error?

For `-d`, point to the directory containing the subject folders. For a CT model, put one DICOM CT series in each subject's CT folder or give the NIfTI file a `CT_` prefix. Check the [input layout](USAGE.md#directory-structure-and-naming-conventions-for-moose) and verify that the directory is writable.

For `-i`, select image files or a flat folder of images with distinct stems and supply `-o`. For DICOM, use `-d`. If a batch fails after writing some masks, inspect `MOOSE_information.json` and the run log.

## Which images should I use for the CT examples?

Use the CT series, including when you start from a PET/CT study. With `-i`, every selected model receives every image in the input folder. Keep only the CTs you intend to segment in that folder. [Choose a CT model](MODELS.md#choose-a-ct-model) for the structures you need.

## What if I have FDG PET or T2-weighted MRI?

Check the [model and input table](MODELS.md#supported-modalities). With `-d`, use the prefix `PT_FDG_` for the FDG brain and face models and `MR_` for `clin_mr_FVM`. A filename prefix helps MOOSE select a file. It cannot verify the tracer or scan protocol.

## Can I process several subjects?

Use `-d` for a collection of subject folders. In Python, `moose()` handles one image per call and `MoosePredictor` can reuse loaded models across a list of images. See the [Python examples](USAGE.md#python-api).
