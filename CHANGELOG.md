# Changelog

## 4.0.1 — 17 December 2026

[First installation](README.md#install-with-python) · [Upgrade an existing installation](UPGRADING.md)

- Skip automatic CUDA compilation if C or C++ compilers or Python headers are missing. This protects batches of five or more scans while keeping GPU streaming enabled. Explicit compilation settings still take precedence.
- Make `-md` use the configured inference cache and include required helper models for offline runs. Explicit `-md-out` exports retain their directory layout.
- Keep existing weights, label IDs and the Docker model cache mount at `/usr/local/models`. The image disables compilation by default.
- Preserve the original NIfTI spatial transforms for multilabel and individual masks when the input coordinates match the restored mask grid. This avoids small header shifts on nearly orthogonal grids. Mask voxels are unchanged. CT intensity scaling, free text and extensions are excluded.

## 4.0.0 — 17 December 2026

### Upgrade notice for 3.2.2 users

[First installation](README.md#install-with-python) · [Migration guide for integrations](docs/upgrading.rst) · [Troubleshooting](FAQ.md)

**Check left and right on earlier outputs.** MOOSE 4.0.0 corrects an input orientation error in
`clin_ct_lungs`, `clin_ct_fast_cardiac`, `clin_ct_ALPACA` and `clin_ct_PUMA`. Review affected
results and rerun original images with the corrected build. For lung lobes, relabeling alone
cannot recover the missing boundaries.

**Keep your weights.** All 25 existing model IDs retain their dataset folders and download URLs.
[Connect your previous cache](UPGRADING.md#reuse-model-weights) before the first run. The new
`clin_ct_anatomy` checkpoint downloads separately when requested.

**Install in a fresh environment.** Python 3.11 or newer is required. The preview used a Git build of nnU-Net that can report the same version as the published package.

- [Python](README.md#install-with-python) — `python -m pip install moosez==4.0.0` installs nnU-Net 2.9.0 from PyPI.
- [Docker](DOCKER.md#run-with-docker) — pull `lalithshiyam/moosez:4.0.0` and keep mounting the model cache at `/usr/local/models`.

**Select a model explicitly.** Use `-m` with the CLI. Keep the public `from moosez import moose` entry point and replace imports from the removed `moosez.workflows` and `moosez.predict` modules.

**Check downstream readers.** In `*_organ_indices.json` the `SNOMED` object now uses structured
DICOM codes in place of `ID` and `name`. Preserve type modifiers such as left and right when
exporting SEG. Background ID 0 is omitted from the label dictionary. Test one known case through
your export and viewing software before processing a batch.

### How models run
- **One pipeline for every model:** each runs through nnU-Net's streaming predictor (`moosez/streaming.py`). An image is
  read once; each model gets it through its nnU-Net reader and its own preprocessing. The label map comes out on the
  grid and in the orientation of the input image.
- **No label-map upsampling:** nnU-Net resamples the network outputs to the input grid before the argmax. MOOSE no
  longer resamples label maps with nearest neighbour, and no longer splits images into chunks.
- **Models trained on images that MOOSE had resampled itself** (every model before `clin_ct_anatomy`) get the same kind
  of input: cubic B-spline resampling on every axis to the model's spacing. Their outputs go back to the input grid
  with trilinear interpolation.
- **Model loading:** all models of a call load once. While the GPU predicts one image, threads read and preprocess
  the next images and write the outputs of finished ones.
- **Registry fields:** a model's registry entry can set its reader, orientation, input resampling and region of
  interest (`moosez/models.py`). A model trained with the current nnU-Net needs none of them: it runs as its plans say.
  Plans that name `NibabelIOWithReorient` are read with `SimpleITKIOWithReorient`, which gives the same arrays.

### New
- Select `-m clin_ct_anatomy` for the published ENHANCE.PET 1.6k CT model with 127 structures, including brain and skull
  and excluding trachea. This optional model is still under evaluation. MOOSE downloads the checkpoint and nnU-Net plans on first use.
- `-i <files or folders> -o <folder>`: image files without subject folders. Every image goes to every model, and the
  outputs go into one folder.
- `-mi <archive.zip>` installs a model from a zip archive that holds its model folder, and prints the model's name.
- Specify the model for inference with `-m` on the CLI or pass it to `moose()` or `MoosePredictor` in Python.
- `MoosePredictor` (Python): models loaded once, any number of images.
- The start banner also cites the streaming-inference paper.

### Changed
- Cross-modality statistics use unsigned label IDs when reslicing masks for SimpleITK 2.6.
- Subject folders (`-d`) keep the 3.2.2 default of writing volume and intensity CSVs. Use `--no-statistics` to
  skip them. Direct file input (`-i`) writes these tables only with `-s` or `--statistics`.
- `-herd` starts one process per GPU, each with its share of the subjects (`-herd N`: N GPUs). It was N parallel
  instances.
- `-b` writes one row for the whole run. There are no per-subject rows or plots any more.
- `MOOSE_information.json`: each subject's file is written when its run (or its `-herd` process) ends.
- A batch with failed predictions exits with an error after saving successful masks and recording the failed cases.
- Statistics are computed from the label map in memory. Volumes are voxel counts times the voxel volume, the same
  values as before. `-sl` files are written by several threads.
- A model named twice runs once.
- Models run in the requested order. This sets the order of the results from `moose()` and which model supplies a
  shared `-sl` file when several models predict the same label name.

### Fixed
- `clin_ct_lungs`, `clin_ct_fast_cardiac`, `clin_ct_ALPACA` and `clin_ct_PUMA` were trained on LAS arrays but were
  given RAS arrays. Their left / right labels came out swapped; they now get LAS arrays.
- Long scans: the chunked resampling shifted label maps along the body axis, by up to 4 mm on a 1940-slice CT.
- `clin_mr_FVM` could not load: its archive holds the model folder one level deeper. Archives are now unpacked wherever
  they hold the model folder.
- Intensity statistics of a second modality failed when its grid differed from the label map's only by rounding.
- The 1 s pauses after progress messages are gone.
- The Docker model cache uses the documented `/usr/local/models` bind mount.

### Removed
- **Dependency:** Dask.
- **Modules:** `moosez/predict.py`, `moosez/workflows.py`, `moosez/nnUNet_custom_trainer/`.
- **Helpers in `image_processing`:** `ImageResampler`, `ImageChunker`, `image_reorient`, `reverse_axes`,
  `extract_labels_and_write`. Use `reslice_label_image` to align label images to a reference grid.
- **Helpers in `moosez`:** `moose_subject`.
