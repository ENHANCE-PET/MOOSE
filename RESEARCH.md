# MOOSE training data

[Software and dataset citations](README.md#citations)

## ENHANCE.PET 1.6k training data

**Dataset citation.** If you use the ENHANCE.PET 1.6k dataset, cite Daria Ferrara, Manuel Pires, Sebastian Gutschmayer et al. [Sharing a whole-/total-body [18F]FDG-PET/CT dataset with CT-derived segmentations: an ENHANCE.PET initiative](https://doi.org/10.1038/s41597-026-07218-y). *Scientific Data* **13**, 869 (2026).

The [ENHANCE.PET](https://enhance.pet/) dataset contains 1,683 FDG PET/CT studies with 130 CT-derived anatomical segmentations per scan. [Science Data Bank](https://doi.org/10.57760/sciencedb.34150) hosts the data.

**Running MOOSE on your scans?** You can skip this download. The models download separately.

<details>
<summary>Download the training data (about 266 GB)</summary>

```sh
moosez -dtd -dd /path/to/download/
```

[Dataset layout](DATA_CARD.md#1-storage-layout-science-data-bank-httpsdoiorg1057760sciencedb34150) · [Download tutorial](DATA_CARD.md#7-access-to-science-db-via-moose-cli) · [Label mapping](DATA_CARD.md#3-segmentation-groups-and-class-mapping-labelsjson)

For dataset support, contact [Lalith Kumar Shiyam Sundar](mailto:Lalith.shiyam@med.uni-muenchen.de).

</details>

[Back to the README](README.md)
