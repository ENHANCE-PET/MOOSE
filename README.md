<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="Images/first-mask.png">
  <img src="Images/first-run.svg" width="100%" alt="MOOSE installation on macOS and Linux, from cloning the repository to viewing a mask on the sample CT. All commands are below.">
</picture>

**MOOSE turns 3D medical images into anatomical masks.** Run it on a **CPU**, an **NVIDIA GPU** (CUDA) or an **Apple silicon GPU** (MPS).

[Install](#install-with-python) · [Docker](DOCKER.md) · [Coding agents](AGENTS.md) · [Models](MODELS.md) · [3D tour](#whole-body-ct-in-3d) · [Python API](USAGE.md#python-api) · [Upgrading](UPGRADING.md) · [Citations](#citations)

> [!IMPORTANT]
> **Upgrading from 3.2.2?** Four CT models could reverse left and right. [Check affected models and integrations](UPGRADING.md) before reusing results. Keep matching weights. Install from `main` below or [pull the Docker preview](DOCKER.md#pull-the-preview-on-linux-x86-64).

## Install with Python

**We packed a CT. You bring a terminal.** Start with [Git](https://git-scm.com/downloads), [Python 3.11+](https://www.python.org/downloads/) and internet access. Copy the block for your system. The first run downloads the organ model (about 0.5 GB).

The final dot on the pip line installs the streaming preview from this checkout of `main`. MOOSE checks for NVIDIA CUDA, Apple MPS and CPU in that order. [Check your device](FAQ.md#how-do-i-check-which-device-moose-used).

### macOS and Linux

```sh
git clone --depth 1 https://github.com/ENHANCE-PET/MOOSE.git
cd MOOSE
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt .
moosez -i examples/ct -o results -m clin_ct_organs
```

<details>
<summary><strong>Windows PowerShell</strong></summary>

```powershell
git clone --depth 1 https://github.com/ENHANCE-PET/MOOSE.git
cd MOOSE
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt .
.\.venv\Scripts\moosez.exe -i examples/ct -o results -m clin_ct_organs
```

</details>

**Using a coding agent?** From the cloned repository, run `python3 scripts/check_install.py`. It installs MOOSE and verifies a fresh prediction. [Agent instructions](AGENTS.md) include Windows and GPU checks.

### Check your first result

When you see **All predictions done!**, open [the sample CT](examples/ct/CT_CPTAC_SAR.nii.gz) in a NIfTI viewer. Load `results/*segmentation*.nii.gz` as an overlay. The gold spot between the lungs is the predicted trachea.

![One axial slice from the included CT with the MOOSE organ mask. Four lung lobes are visible in this slice. Label 19 marks the trachea.](Images/label-guide.svg)

Look up the label IDs in `results/clin_CT_organs_organ_indices.json`. The `accelerator` field in `results/MOOSE_information.json` tells you which device ran the model.

[Run your own scans](USAGE.md) · [Choose a model](MODELS.md) · [Troubleshooting](FAQ.md) · [View the final frame](Images/first-mask.png)

## Whole-body CT in 3D

**One CT, from head to toe.** Follow the spine from C1 to L5 and watch 12 pairs of ribs open around the heart. The first-run example comes from this same scan.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="Images/anatomy-poster.png">
  <img src="Images/anatomy.webp" width="100%" alt="A 3D tour of one CT highlights lung lobes, spinal regions, ribs, heart chambers, vessels and abdominal organs. At L3, the view separates subcutaneous fat, skeletal muscle and visceral fat before moving to the legs.">
</picture>

[**Download the full film** · 48 seconds, 1080p, 48 fps](https://raw.githubusercontent.com/ENHANCE-PET/MOOSE/main/Images/MOOSE.mp4) · [Body composition at L3](MODELS.md#body-composition-at-l3) · [Aligned views](Images/anatomy.png)

For the film, we moved the predicted surfaces apart. The saved masks stay on the CT grid. [Scan and model credits](examples/ct/README.md)

CT adapted from [CPTAC-SAR](https://doi.org/10.7937/tcia.2019.9bt23r95), NCI CPTAC and The Cancer Imaging Archive, via Imaging Data Commons. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Explore MOOSE

| I want to… | Start here |
| --- | --- |
| See what MOOSE can segment | [22 CT models, FDG PET and MRI](MODELS.md) · [Label IDs](MODEL_LABELS.md) |
| Work with my own data | [NIfTI and DICOM](USAGE.md) · [Python API](USAGE.md#python-api) |
| Deploy or upgrade | [Docker](DOCKER.md) · [Reuse weights](UPGRADING.md#reuse-model-weights) · [Integration checklist](UPGRADING.md#integration-checklist) |
| Get the training data | [ENHANCE.PET 1.6k download guide](RESEARCH.md#enhancepet-16k-training-data) |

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

If a command goes sideways, start with the [FAQ](FAQ.md), [join us on Discord](https://discord.gg/9uTHYhWCA5) or [open an issue](https://github.com/ENHANCE-PET/MOOSE/issues).

[Documentation](https://moosez.rtfd.io/en/latest/) · [PyPI](https://pypi.org/project/moosez/) · [Changelog](CHANGELOG.md) · [Code license](LICENSE) · [Model license](https://creativecommons.org/licenses/by/4.0/)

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
