# Run your own scans

Start in the `moose-demo` folder from the README. In a new macOS or Linux terminal, activate the environment again with `source .venv/bin/activate`. In PowerShell, use `.\.venv\Scripts\moosez.exe` in place of `moosez`.

**One chest CT.** Replace `chest.nii.gz` with the path to your scan. This example segments the lung lobes.

```sh
moosez -i "chest.nii.gz" -o chest-results -m clin_ct_lungs
```

Read the command from left to right. `-i` selects the input, `-o` chooses where to save the mask and `-m` selects the model. Add `-s` for measurements.

**A folder of CTs.** For five or more scans on an NVIDIA GPU, check the [Linux batch setting](FAQ.md#can-i-run-large-batches-on-an-nvidia-gpu) before you start. Keep filenames distinct. This example runs the 127-structure model (still in testing) on each image in `scans`.

```sh
moosez -i scans -o scan-results -m clin_ct_anatomy
```

**DICOM or NIfTI subjects.** Use a writable copy of the [subject folders](#directory-structure-and-naming-conventions-for-moose). Each subject gets a timestamped `moosez-…` folder with masks and CSVs.

```sh
moosez -d subjects -m clin_ct_organs clin_ct_lungs
```

**Using Docker?** For NIfTI scans, repeat the `docker run` command with your input folder in place of `$PWD/examples/ct` and a fresh output folder. For DICOM, see the [subject folder example](docs/installation.rst).

## Directory structure and naming conventions for MOOSE

Here’s an example for `-d subjects`. The first subject has a DICOM series. The second has a NIfTI file with the [CT prefix](MODELS.md#supported-modalities). MOOSE skips subjects without a matching input.

```text
subjects/
├── S01/
│   └── CT/
│       ├── 0001.dcm
│       └── 0002.dcm
└── S02/
    └── CT_S02.nii.gz
```

## Usage guide

### Command line

For `-d`, MOOSE processes subject folders and writes volume and intensity tables by default. Use `--no-statistics` to skip them. To run multiple models, list them after `-m`.

```sh
moosez -d subjects -m clin_ct_organs clin_ct_ribs clin_ct_vertebrae
```

For `-i`, MOOSE reads `.nii.gz`, `.nii`, `.mha` and `.nrrd` files at the top level of each folder. Use `-s` for tables and `-sl` for individual masks.

```sh
moosez -i scans -o results -m clin_ct_organs -s -sl
```

| Output in `results/` | Contents |
| --- | --- |
| `<prefix>segmentation_<stem>.nii.gz` | Multilabel mask on the input grid |
| `<prefix>organ_indices.json` | Model-specific label IDs, names and available codes |
| `MOOSE_information.json` | Run details and output paths |
| `stats/` | Volume and intensity CSVs when requested |
| `individual_segmentations/<prefix><stem>/` | One file per structure present when requested |

**Have a herd of GPUs?** For subject folders, `-herd` starts one process per GPU. Use `-herd 2` to request two GPUs.

```sh
moosez -d subjects -m clin_ct_organs -herd 2
```

### Python API

Both `moose()` and `MoosePredictor` select the device automatically. To choose a device yourself, pass `accelerator="cpu"`, `accelerator="cuda"` or `accelerator="mps"` on a system that supports it.

`moose()` returns two lists, the segmentation results and the corresponding model descriptors. A file path returns a saved path, a SimpleITK image returns an image and a `(numpy_array, spacing)` tuple returns an array. For arrays, use RAS orientation, array order `(z, y, x)` and spacing order `(x, y, z)`.

```python
from pathlib import Path
from moosez import moose

if __name__ == "__main__":
    Path("results").mkdir(exist_ok=True)
    masks, models = moose(
        input_data="examples/ct/CT_CPTAC_SAR.nii.gz",
        model_names="clin_ct_organs",
        output_dir="results",
    )
    print(masks[0])
```

For many images, load the models once. Each result is a dictionary of SimpleITK label images keyed by model name.

```python
from moosez import MoosePredictor

if __name__ == "__main__":
    with MoosePredictor(["clin_ct_organs", "clin_ct_ribs"]) as predictor:
        results = predictor.predict(["ct_1.nii.gz", "ct_2.nii.gz"])
```

[Back to the README](README.md)
