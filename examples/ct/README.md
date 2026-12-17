# MOOSE sample CT and 3D film

[CT_CPTAC_SAR.nii.gz](CT_CPTAC_SAR.nii.gz) is a 66-slice chest crop from the same public CT used in the whole-body animation. It contains image intensities only. MOOSE generates the masks when you run [the example](../../README.md#install-with-python).

## Source and reuse

National Cancer Institute Clinical Proteomic Tumor Analysis Consortium (CPTAC). (2019). *The Clinical Proteomic Tumor Analysis Consortium Sarcomas Collection (CPTAC-SAR)* (Version 11) [dataset]. The Cancer Imaging Archive. [doi:10.7937/tcia.2019.9bt23r95](https://doi.org/10.7937/tcia.2019.9bt23r95).

We obtained the CT through the [NCI Imaging Data Commons](https://portal.imaging.datacommons.cancer.gov/) (IDC v25). The [collection](https://www.cancerimagingarchive.net/collection/cptac-sar/) and this derived image are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Keep the attribution, link to the license and indicate any further changes when sharing the image.

- Collection `cptac_sar`, case `C3N-00875`
- CT series `1.3.6.1.4.1.14519.5.2.1.3320.3273.193828570195012288011029757668`
- Original grid of 512 × 512 × 975 voxels at 0.9765625 × 0.9765625 × 2 mm

## Processing

We converted the CT to NIfTI, reoriented it to RAS and took the zero-based crop `[67:451, 93:477, 695:827]`. We averaged each 2 × 2 × 2 block, rounded to the nearest integer and centered each output voxel on its block. The resulting grid is 192 × 192 × 66 at 1.953125 × 1.953125 × 4 mm. The new NIfTI header includes the spatial transform and no DICOM metadata.

## What each view shows

The [56-second film](https://github.com/user-attachments/assets/8f615aa7-73dc-4ed9-81b1-3ad77547590b) opens with the MOOSE artwork and closes with the DIGITX wordmark. The anatomy sequence between them shows predictions from the full scan. The [first run](../../README.md#install-with-python) uses the smaller chest crop.

- **First run.** `clin_ct_organs` on the 66-slice chest crop. The example overlay uses axial slice 38, counting from one in RAS order.
- **Anatomical tour.** We combined predictions from `clin_ct_cardiac`, `clin_ct_muscles`, `clin_ct_organs`, `clin_ct_peripheral_bones`, `clin_ct_ribs`, `clin_ct_vertebrae`, `clin_ct_lungs` and `clin_ct_digestive`. The dental and face models (`clin_ct_dental` and `clin_ct_face`) used a head crop. We restored the results to the original CT grid before rendering.
- **Body composition at L3.** `clin_ct_fast_vertebrae` located the third lumbar vertebra. On this CT, the three masks from [`clin_ct_body_composition`](../../MODEL_LABELS.md#clin_ct_body_composition) span the same 25 axial slices as L3. The animation separates subcutaneous fat, skeletal muscle and visceral fat from this one region to show each tissue clearly.
- **Aligned still.** The CT maximum-intensity projection sits beside three views of the `clin_ct_anatomy` output on the full volume.

The brackets show structures present in this scan. Each rib from 1 to 12 on both sides and each vertebra from C1 to L5 has its own mask value. The [full label list](../../MODEL_LABELS.md) also includes labels for a 13th rib and L6.

We excluded the scanner table from the projection. We smoothed label surfaces, applied display colors and moved structures apart for illustration. The tour shows model predictions. No expert reference contours were used. MOOSE writes masks on the input grid. Rendering is a separate step.

[Browse the model label IDs](../../MODEL_LABELS.md)
