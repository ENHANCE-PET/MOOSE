https://github.com/user-attachments/assets/8f615aa7-73dc-4ed9-81b1-3ad77547590b

[▶ Play MOOSE · 0:56](https://github.com/user-attachments/assets/8f615aa7-73dc-4ed9-81b1-3ad77547590b) · [Download high-quality MP4](https://raw.githubusercontent.com/ENHANCE-PET/MOOSE/main/Images/MOOSE.mp4)

**MOOSE turns 3D medical images into anatomical masks.** It runs on a **CPU**, an **NVIDIA GPU** (CUDA) or an **Apple silicon GPU** (MPS).

**New to MOOSE?** [Run your first CT with Python](#install-with-python) or [use Docker](https://github.com/ENHANCE-PET/MOOSE/blob/main/DOCKER.md). [Using a coding agent?](https://github.com/ENHANCE-PET/MOOSE/blob/main/AGENTS.md)

**Already using MOOSE?** [Upgrade to 4.0.1](#upgrade-to-401) · [Check your integration](https://github.com/ENHANCE-PET/MOOSE/blob/main/UPGRADING.md#integration-checklist) · [Browse models and labels](https://github.com/ENHANCE-PET/MOOSE/blob/main/MODELS.md) · [Citations](#citations)

> [!IMPORTANT]
> **Coming from 3.2.2?** Four CT models could reverse left and right. [Check affected models and rerun affected scans](https://github.com/ENHANCE-PET/MOOSE/blob/main/UPGRADING.md#from-322-or-the-streaming-preview) before reusing results. Keep matching weights and use a fresh Python environment.

## Install with Python

Start with one chest CT. [uv](https://docs.astral.sh/uv/getting-started/installation/) gets Python 3.13 and creates a separate environment for MOOSE. It installs [MOOSE 4.0.1 from PyPI](https://pypi.org/project/moosez/4.0.1/) with nnU-Net 2.9.0. **You can run the example on CPU or GPU.** MOOSE checks for NVIDIA CUDA, Apple silicon MPS and CPU in that order.

Use a terminal in a writable folder. Keep internet access on for the first run. Python packages can take several GB, and the first prediction downloads about 0.5 GB of model weights. [Prefer Docker?](https://github.com/ENHANCE-PET/MOOSE/blob/main/DOCKER.md)

### macOS and Linux

**1. Install uv.** Skip this step if `uv --version` already works.

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

**2. Install MOOSE and run the example.** Start in a folder that doesn’t already contain `moose-demo`.

```sh
mkdir moose-demo
cd moose-demo
uv venv --python 3.13
source .venv/bin/activate
uv pip install moosez==4.0.1
curl -fL https://raw.githubusercontent.com/ENHANCE-PET/MOOSE/main/examples/ct/CT_CPTAC_SAR.nii.gz -o CT_CPTAC_SAR.nii.gz
moosez -i CT_CPTAC_SAR.nii.gz -o results -m clin_ct_organs
```

<details>
<summary><strong>Windows PowerShell</strong></summary>

If `uv --version` fails, install uv with WinGet and reopen PowerShell.

```powershell
winget install --id=astral-sh.uv -e
```

Start in a folder that doesn’t already contain `moose-demo`. You can run the example without changing your PowerShell execution policy.

```powershell
mkdir moose-demo
cd moose-demo
uv venv --python 3.13
uv pip install --python .venv\Scripts\python.exe moosez==4.0.1
curl.exe -fL https://raw.githubusercontent.com/ENHANCE-PET/MOOSE/main/examples/ct/CT_CPTAC_SAR.nii.gz -o CT_CPTAC_SAR.nii.gz
.\.venv\Scripts\moosez.exe -i CT_CPTAC_SAR.nii.gz -o results -m clin_ct_organs
```

</details>

<details>
<summary><strong>Already use pip? Install without uv</strong></summary>

Use Python 3.11–3.14. We recommend Python 3.13. In a fresh virtual environment, run `python -m pip install moosez==4.0.1`. To create the environment from scratch, choose the block for your system.

**macOS and Linux**

```sh
mkdir moose-demo
cd moose-demo
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install moosez==4.0.1
```

**Windows PowerShell**

```powershell
mkdir moose-demo
cd moose-demo
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install moosez==4.0.1
```

Run the last two lines of the example for your system to download and segment the CT. [Help with Python 3.15](https://github.com/ENHANCE-PET/MOOSE/blob/main/FAQ.md#why-does-python-gdcm-fail-to-build)

</details>

**NVIDIA batches** work without installing a compiler. MOOSE 4.0.1 skips automatic compilation when it can’t find the required tools and keeps GPU streaming enabled.

<details>
<summary><strong>Optional compiler setup for Linux GPU batches</strong></summary>

Skip this for the sample CT, CPU runs, Apple silicon and the updated Docker image. To let nnU-Net compile code for larger CUDA batches, install the system tools once. These commands require administrator access.

**Ubuntu or Debian**

```sh
sudo apt-get update
sudo apt-get install build-essential
```

**Fedora**

```sh
sudo dnf install gcc gcc-c++ glibc-devel
```

Check the tools in the same environment that runs MOOSE. If you previously disabled compilation, `unset` restores nnU-Net’s automatic behavior.

```sh
gcc --version
g++ --version
unset nnUNet_compile
```

A uv-managed Python normally includes the Python headers. If you see a compiler error, run `export nnUNet_compile=false` and retry in a fresh output folder. [GPU batch troubleshooting](https://github.com/ENHANCE-PET/MOOSE/blob/main/FAQ.md#can-i-run-large-batches-on-an-nvidia-gpu)

</details>

**Using a coding agent?** From a [source checkout](https://github.com/ENHANCE-PET/MOOSE), run `python3 scripts/check_install.py --pypi --json`. It installs the release in a separate environment, runs the sample CT and checks the mask. [Agent instructions](https://github.com/ENHANCE-PET/MOOSE/blob/main/AGENTS.md) cover local edits, existing installs and GPU checks.

### Check your first result

When you see **All predictions done!**, open `CT_CPTAC_SAR.nii.gz` in a NIfTI viewer. Load `results/*segmentation*.nii.gz` as an overlay. The gold spot between the lungs is the predicted trachea.

![One axial slice from the sample CT with the MOOSE organ mask. Four lung lobes are visible in this slice. Label 19 marks the trachea.](https://raw.githubusercontent.com/ENHANCE-PET/MOOSE/main/Images/label-guide.svg)

To run MOOSE again, open `moose-demo` in a terminal and run `source .venv/bin/activate` on macOS or Linux. In PowerShell, keep using `.\.venv\Scripts\moosez.exe`.

Look up the label IDs in `results/clin_CT_organs_organ_indices.json`. The `accelerator` field in `results/MOOSE_information.json` tells you which device ran the model.

[Run your own scans](https://github.com/ENHANCE-PET/MOOSE/blob/main/USAGE.md) · [Choose a model](https://github.com/ENHANCE-PET/MOOSE/blob/main/MODELS.md) · [Troubleshooting](https://github.com/ENHANCE-PET/MOOSE/blob/main/FAQ.md)

## Upgrade to 4.0.1

**From 4.0.0** · Keep your model weights. Activate the environment you use for MOOSE and choose one command.

| How you installed MOOSE | How to update |
| --- | --- |
| uv | `uv pip install --upgrade moosez==4.0.1` |
| pip | `python -m pip install --upgrade moosez==4.0.1` |
| Docker | `docker pull lalithshiyam/moosez:4.0.1` and recreate your container using that tag. Keep the volume at `/usr/local/models`. |

**From 3.2.2 or the streaming preview** · [Save your cache and follow the migration guide](https://github.com/ENHANCE-PET/MOOSE/blob/main/UPGRADING.md#from-322-or-the-streaming-preview). Use a fresh Python environment even if the preview already reports nnU-Net 2.9.0.

**Check the update** · Run one familiar scan in a new output folder. Check that `MOOSE_information.json` reports `tool_version` **4.0.1**, then compare the overlay and statistics. Version 4.0.1 preserves the original NIfTI spatial transforms when the output grid matches the input and handles missing compiler tools on NVIDIA GPUs. [See the changes](https://github.com/ENHANCE-PET/MOOSE/blob/main/CHANGELOG.md).

**Want more structures?** Run `moosez -i CT_CPTAC_SAR.nii.gz -o anatomy -m clin_ct_anatomy` from the demo folder. The 127-structure model downloads its own weights on first use. [Add it to an existing Docker setup](https://github.com/ENHANCE-PET/MOOSE/blob/main/DOCKER.md#add-the-127-label-anatomy-model-to-an-existing-cache).

## Explore MOOSE

| I want to… | Start here |
| --- | --- |
| See what MOOSE can segment | [22 CT models, FDG PET and MRI](https://github.com/ENHANCE-PET/MOOSE/blob/main/MODELS.md) · [Label IDs](https://github.com/ENHANCE-PET/MOOSE/blob/main/MODEL_LABELS.md) |
| Inspect the CT from the film | [Aligned views](https://github.com/ENHANCE-PET/MOOSE/blob/main/Images/anatomy.png) · [Body composition at L3](https://github.com/ENHANCE-PET/MOOSE/blob/main/MODELS.md#body-composition-at-l3) · [Scan credits and rendering notes](https://github.com/ENHANCE-PET/MOOSE/blob/main/examples/ct/README.md) |
| Work with my own data | [NIfTI and DICOM](https://github.com/ENHANCE-PET/MOOSE/blob/main/USAGE.md) · [Python API](https://github.com/ENHANCE-PET/MOOSE/blob/main/USAGE.md#python-api) |
| Deploy or upgrade | [Docker](https://github.com/ENHANCE-PET/MOOSE/blob/main/DOCKER.md) · [Reuse weights](https://github.com/ENHANCE-PET/MOOSE/blob/main/UPGRADING.md#reuse-model-weights) · [Integration checklist](https://github.com/ENHANCE-PET/MOOSE/blob/main/UPGRADING.md#integration-checklist) |
| Get the training data | [ENHANCE.PET 1.6k download guide](https://github.com/ENHANCE-PET/MOOSE/blob/main/RESEARCH.md#enhancepet-16k-training-data) |

## Citations

Please cite the software and methods you used. If you also used the ENHANCE.PET 1.6k dataset, include the dataset paper.

| What you used | Reference |
| --- | --- |
| **MOOSE** | Shiyam Sundar LK et al. [Fully Automated, Semantic Segmentation of Whole-Body ¹⁸F-FDG PET/CT Images Based on Data-Centric Artificial Intelligence](https://doi.org/10.2967/jnumed.122.264063). *Journal of Nuclear Medicine* **63**, 1941–1948 (2022). |
| **Streaming inference or `clin_ct_anatomy`** | Isensee F et al. [Segment Everything, Materialize Nothing: Exact Streaming Inference for Many-Class 3D Segmentation](https://arxiv.org/abs/2611.27630). *arXiv:2611.27630* (2026), preprint. |
| **nnU-Net** | Isensee F et al. [nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation](https://doi.org/10.1038/s41592-020-01008-z). *Nature Methods* **18**, 203–211 (2021). |
| **ENHANCE.PET 1.6k dataset** | Ferrara D, Pires M, Gutschmayer S et al. [Sharing a whole-/total-body [18F]FDG-PET/CT dataset with CT-derived segmentations: an ENHANCE.PET initiative](https://doi.org/10.1038/s41597-026-07218-y). *Scientific Data* **13**, 869 (2026). |

## Community

MOOSE started with the [Quantitative Imaging and Medical Physics (QIMP) team](https://mpbmt.meduniwien.ac.at/en/about-us/research-groups/quantitative-imaging-and-medical-physics-team/) at the Medical University of Vienna. Today, [DIGITX](https://thedigitxlab.com/) at LMU Munich develops and maintains MOOSE. The project is part of [ENHANCE.PET](https://enhance.pet/), an open-source initiative.

If a command goes sideways, start with the [FAQ](https://github.com/ENHANCE-PET/MOOSE/blob/main/FAQ.md), [join us on Discord](https://discord.gg/9uTHYhWCA5) or [open an issue](https://github.com/ENHANCE-PET/MOOSE/issues).

[Documentation](https://moosez.rtfd.io/en/latest/) · [PyPI](https://pypi.org/project/moosez/) · [Changelog](https://github.com/ENHANCE-PET/MOOSE/blob/main/CHANGELOG.md) · [Code license](https://github.com/ENHANCE-PET/MOOSE/blob/main/LICENSE) · [Model license](https://creativecommons.org/licenses/by/4.0/)

## Contributors

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->
<table>
  <tbody>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/LalithShiyam"><img src="https://github.com/LalithShiyam.png?size=100" width="100px" height="100px" alt="Lalith Kumar Shiyam Sundar"/><br /><sub><b>Lalith Kumar Shiyam Sundar</b></sub></a><br /><a href="https://github.com/ENHANCE-PET/MOOSE/commits?author=LalithShiyam" title="Code">💻</a> <a href="https://github.com/ENHANCE-PET/MOOSE/commits?author=LalithShiyam" title="Documentation">📖</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/Keyn34"><img src="https://github.com/Keyn34.png?size=100" width="100px" height="100px" alt="Sebastian Gutschmayer"/><br /><sub><b>Sebastian Gutschmayer</b></sub></a><br /><a href="https://github.com/ENHANCE-PET/MOOSE/commits?author=Keyn34" title="Code">💻</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/n7k-dobri"><img src="https://avatars.githubusercontent.com/u/114534264?v=4&size=100" width="100px" height="100px" alt="n7k-dobri"/><br /><sub><b>n7k-dobri</b></sub></a><br /><a href="https://github.com/ENHANCE-PET/MOOSE/commits?author=n7k-dobri" title="Code">💻</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/mprires"><img src="https://avatars.githubusercontent.com/u/48754309?v=4&size=100" width="100px" height="100px" alt="Manuel Pires"/><br /><sub><b>Manuel Pires</b></sub></a><br /><a href="https://github.com/ENHANCE-PET/MOOSE/commits?author=mprires" title="Code">💻</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://www.meduniwien.ac.at/web/forschung/researcher-profiles/researcher-profiles/index.php?id=688&res=zacharias_chalampalakis1"><img src="https://avatars.githubusercontent.com/u/62066397?v=4&size=100" width="100px" height="100px" alt="Zach Chalampalakis"/><br /><sub><b>Zach Chalampalakis</b></sub></a><br /><a href="https://github.com/ENHANCE-PET/MOOSE/commits?author=zax0s" title="Code">💻</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/dhaberl"><img src="https://avatars.githubusercontent.com/u/54232863?v=4&size=100" width="100px" height="100px" alt="David Haberl"/><br /><sub><b>David Haberl</b></sub></a><br /><a href="https://github.com/ENHANCE-PET/MOOSE/commits?author=dhaberl" title="Code">💻</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/W7ebere"><img src="https://avatars.githubusercontent.com/u/166598214?v=4&size=100" width="100px" height="100px" alt="W7ebere"/><br /><sub><b>W7ebere</b></sub></a><br /><a href="https://github.com/ENHANCE-PET/MOOSE/commits?author=W7ebere" title="Documentation">📖</a></td>
    </tr>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/Kazezaka"><img src="https://avatars.githubusercontent.com/u/29598301?v=4&size=100" width="100px" height="100px" alt="Kazezaka"/><br /><sub><b>Kazezaka</b></sub></a><br /><a href="https://github.com/ENHANCE-PET/MOOSE/commits?author=Kazezaka" title="Code">💻</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://ltetrel.github.io/"><img src="https://avatars.githubusercontent.com/u/37963074?v=4&size=100" width="100px" height="100px" alt="Loic Tetrel"/><br /><sub><b>Loic Tetrel</b></sub></a><br /><a href="https://github.com/ENHANCE-PET/MOOSE/commits?author=ltetrel" title="Code">💻</a> <a href="https://github.com/ENHANCE-PET/MOOSE/commits?author=ltetrel" title="Documentation">📖</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://www.kitware.com"><img src="https://avatars.githubusercontent.com/u/87549?v=4&size=100" width="100px" height="100px" alt="Kitware, Inc."/><br /><sub><b>Kitware, Inc.</b></sub></a><br /><a href="https://github.com/ENHANCE-PET/MOOSE/commits?author=Kitware" title="Code">💻</a> <a href="https://github.com/ENHANCE-PET/MOOSE/commits?author=Kitware" title="Documentation">📖</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://khoanguyen.me"><img src="https://avatars.githubusercontent.com/u/3049054?v=4&size=100" width="100px" height="100px" alt="Khoa Nguyen"/><br /><sub><b>Khoa Nguyen</b></sub></a><br /><a href="https://github.com/ENHANCE-PET/MOOSE/commits?author=thangngoc89" title="Code">💻</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/FabianIsensee"><img src="https://avatars.githubusercontent.com/u/11302164?v=4&size=100" width="100px" height="100px" alt="Fabian Isensee"/><br /><sub><b>Fabian Isensee</b></sub></a><br /><a href="https://github.com/ENHANCE-PET/MOOSE/commits?author=FabianIsensee" title="Code">💻</a> <a href="#citations" title="Research">🔬</a></td>
    </tr>
  </tbody>
</table>

<!-- markdownlint-restore -->
<!-- prettier-ignore-end -->

<!-- ALL-CONTRIBUTORS-LIST:END -->

---

You made it to the end of the README. Welcome to the herd.

[Back to the first run](#install-with-python)
