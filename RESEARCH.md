# MOOSE for research

## Citations

Cite the software and methods you used. If you also used the training data, see the [dataset citation](#enhancepet-16k-training-data).

| What you used | Paper |
| --- | --- |
| MOOSE | [Shiyam Sundar et al. · Journal of Nuclear Medicine](https://doi.org/10.2967/jnumed.122.264063) |
| The streaming pipeline or `clin_ct_anatomy` | [Isensee et al. · Segment Everything, Materialize Nothing](https://arxiv.org/abs/2611.27630) |
| nnU-Net | [Isensee et al. · Nature Methods](https://doi.org/10.1038/s41592-020-01008-z) |

<details>
<summary>Software and method references</summary>

- Shiyam Sundar, L. K., Yu, J., Muzik, O., Kulterer, O., Fueger, B. J., Kifjak, D., Nakuz, T., Shin, H. M., Sima, A. K., Kitzmantl, D., Badawi, R. D., Nardo, L., Cherry, S. R., Spencer, B. A., Hacker, M., & Beyer, T. (2022). Fully-automated, semantic segmentation of whole-body <sup>18</sup>F-FDG PET/CT images based on data-centric artificial intelligence. *Journal of Nuclear Medicine*. https://doi.org/10.2967/jnumed.122.264063
- Isensee, F., Jaeger, P.F., Kohl, S.A.A. et al. nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. Nat Methods 18, 203–211 (2021). https://doi.org/10.1038/s41592-020-01008-z
- Isensee, F., Wasserthal, J., Shiyam Sundar, L. K., Rokuss, M., Langenberg, M., Ulrich Harsy, C., Happold, S. M., & Maier-Hein, K. H. (2026). Segment Everything, Materialize Nothing: Exact Streaming Inference for Many-Class 3D Segmentation. arXiv:2611.27630. (streaming inference and the `clin_ct_anatomy` model)

</details>

## ENHANCE.PET 1.6k training data

**Dataset citation.** If you use the ENHANCE.PET 1.6k dataset, cite Daria Ferrara, Manuel Pires, S. Gutschmayer et al. [Sharing a whole-/total-body [18F]FDG-PET/CT dataset with CT-derived segmentations: an ENHANCE.PET initiative](https://doi.org/10.1038/s41597-026-07218-y). *Scientific Data* **13**, 869 (2026).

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
