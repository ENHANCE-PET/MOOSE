# Choose a MOOSE model

[CT](#choose-a-ct-model) · [FDG PET and MRI](#other-supported-inputs) · [All label IDs](MODEL_LABELS.md) · [First run](README.md#install-with-python)

## Supported modalities

Match the model to your scan. In subject mode (`-d`), MOOSE uses the start of each NIfTI filename to find the right image.

| Image | Model and task | Example filename |
| --- | --- | --- |
| CT | `clin_ct_lungs` for lung lobes, `clin_ct_organs` for organs and [other CT models](#choose-a-ct-model) | `CT_S01.nii.gz` |
| FDG PET | `clin_pt_fdg_brain_v1` for brain regions, `clin_pt_fdg_face` for the face | `PT_FDG_S01.nii.gz` |
| T2-weighted MRI | `clin_mr_FVM` produces one foreground label, `structure` | `MR_S01.nii.gz` |

Direct input (`-i`) needs no prefix. Every selected model receives every image. Use distinct filenames and run CT and PET files separately in this mode.

## Available segmentation models

### Choose a CT model

**21 clinical CT models and one preclinical CT model.** Open a group to see the targets. Select a model name for its exact label IDs. For PET/CT studies, give these models the CT series.

A label count is the number of possible outputs. For example, the rib model reserves a label for a 13th rib on each side. [Browse every label](MODEL_LABELS.md) or search the list with Ctrl+F or ⌘F.

<details>
<summary><strong>Whole body and organs</strong> · 7 models</summary>

| Model for `-m` | Labels | What it segments |
| --- | ---: | --- |
| [`clin_ct_anatomy`](MODEL_LABELS.md#clin_ct_anatomy) | 127 | Brain, skull, five lung lobes, heart chambers, vessels, abdominal and pelvic organs, thyroid, muscles, bones, individual ribs and vertebrae. Excludes the trachea. |
| [`clin_ct_organs`](MODEL_LABELS.md#clin_ct_organs) | 19 | Adrenal glands, bladder, brain, gallbladder, kidneys, liver, five lung lobes, pancreas, spleen, stomach, thyroid lobes and trachea. |
| [`clin_ct_fast_organs`](MODEL_LABELS.md#clin_ct_fast_organs) | 19 | Same 19 labels as `clin_ct_organs`, including the trachea. |
| [`clin_ct_body`](MODEL_LABELS.md#clin_ct_body) | 4 | Head, body, arms and legs. |
| [`clin_ct_PUMA`](MODEL_LABELS.md#clin_ct_puma) | 23 | Spleen, kidneys, gallbladder, liver, stomach, pancreas, adrenal glands, lungs, myocardium, four heart chambers, pulmonary artery, aorta, inferior vena cava, esophagus, trachea, digestive tract, brain, skeleton, muscles and bladder. |
| [`clin_ct_PUMA4`](MODEL_LABELS.md#clin_ct_puma4) | 22 | Spleen, kidneys, gallbladder, liver, stomach, pancreas, adrenal glands, lungs, heart, vessels, esophagus, trachea, small bowel, duodenum, colon, brain, skeleton, subcutaneous and visceral fat, muscles, bladder and a filler label. |
| [`clin_ct_digestive`](MODEL_LABELS.md#clin_ct_digestive) | 4 | Colon, duodenum, esophagus and small bowel. |

</details>

<details>
<summary><strong>Lung lobes, heart and blood vessels</strong> · 4 models</summary>

| Model for `-m` | Labels | What it segments |
| --- | ---: | --- |
| [`clin_ct_lungs`](MODEL_LABELS.md#clin_ct_lungs) | 5 | Left upper and lower lobes, right upper, middle and lower lobes. The right middle lobe is label 4. |
| [`clin_ct_cardiac`](MODEL_LABELS.md#clin_ct_cardiac) | 13 | Myocardium, four heart chambers, aorta, left and right iliac arteries and veins, inferior vena cava, portal and splenic vein region, and pulmonary artery. |
| [`clin_ct_fast_cardiac`](MODEL_LABELS.md#clin_ct_fast_cardiac) | 13 | Same 13 labels as `clin_ct_cardiac`. |
| [`clin_ct_ALPACA`](MODEL_LABELS.md#clin_ct_alpaca) | 6 | Left and right ventricles, pulmonary artery, left and right iliac arteries, and aorta. |

</details>

<details>
<summary><strong>Peripheral bones, spine, pelvis and ribs</strong> · 5 models</summary>

| Model for `-m` | Labels | What it segments |
| --- | ---: | --- |
| [`clin_ct_peripheral_bones`](MODEL_LABELS.md#clin_ct_peripheral_bones) | 31 | Skull plus left and right clavicles, scapulae, humeri, radii, ulnae, carpals, metacarpals, fingers, femora, patellae, tibiae, fibulae, tarsals, metatarsals and toes. |
| [`clin_ct_vertebrae`](MODEL_LABELS.md#clin_ct_vertebrae) | 28 | C1–C7, T1–T12, L1–L6, left and right hip bones, and sacrum. |
| [`clin_ct_fast_vertebrae`](MODEL_LABELS.md#clin_ct_fast_vertebrae) | 28 | Same 28 labels as `clin_ct_vertebrae`. |
| [`clin_ct_ribs`](MODEL_LABELS.md#clin_ct_ribs) | 27 | Separate labels for ribs 1–13 on each side and one for the sternum. |
| [`clin_ct_all_bones_v1`](MODEL_LABELS.md#clin_ct_all_bones_v1) | 20 | Skull, spine, rib cage, sternum, pelvis, clavicles, scapulae, humeri, radii, ulnae, carpals, metacarpals, fingers, femora, patellae, tibiae, fibulae, tarsals, metatarsals and toes. |

</details>

<details>
<summary><strong>Muscle, fat and body composition</strong> · 3 models</summary>

| Model for `-m` | Labels | What it segments |
| --- | ---: | --- |
| [`clin_ct_body_composition`](MODEL_LABELS.md#clin_ct_body_composition) | 3 | Skeletal muscle, subcutaneous fat and visceral fat. Uses `clin_ct_fast_vertebrae` to find the lumbar region. The output covers L3. |
| [`clin_ct_muscles`](MODEL_LABELS.md#clin_ct_muscles) | 10 | Left and right deep back muscles, gluteus maximus, medius and minimus, and iliopsoas. |
| [`clin_ct_fat_old`](MODEL_LABELS.md#clin_ct_fat_old) | 8 | Spinal cord, skeletal muscle, subcutaneous, visceral and thoracic fat, eyes, testicles and prostate. |

#### Body composition at L3

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="Images/body-composition-l3.png">
  <img src="Images/body-composition-l3.webp" width="100%" alt="Subcutaneous fat, skeletal muscle and visceral fat separate at the third lumbar vertebra.">
</picture>

On [this CT](examples/ct/README.md), all three masks cover the same 25 slices at L3. We separated the tissues vertically for the animation. [Watch the film](https://github.com/user-attachments/assets/8f615aa7-73dc-4ed9-81b1-3ad77547590b).

</details>

<details>
<summary><strong>Face, ears and teeth</strong> · 2 models</summary>

| Model for `-m` | Labels | What it segments |
| --- | ---: | --- |
| [`clin_ct_dental`](MODEL_LABELS.md#clin_ct_dental) | 5 | Upper skull, mandible, upper and lower teeth, and mandibular canal. |
| [`clin_ct_face`](MODEL_LABELS.md#clin_ct_face) | 2 | Face and external ear. |

</details>

<details>
<summary><strong>Preclinical CT</strong> · 1 model</summary>

| Model for `-m` | Labels | What it segments |
| --- | ---: | --- |
| [`preclin_ct_legs`](MODEL_LABELS.md#preclin_ct_legs) | 2 | Right and left leg muscle groups. |

</details>

### Other supported inputs

<details>
<summary><strong>FDG PET and T2-weighted MRI</strong> · 3 models</summary>

| Model for `-m` | Labels | What it segments |
| --- | ---: | --- |
| [`clin_pt_fdg_brain_v1`](MODEL_LABELS.md#clin_pt_fdg_brain_v1) | 83 | Cortical and subcortical regions, cerebellum, brainstem, ventricles and corpus callosum. |
| [`clin_pt_fdg_face`](MODEL_LABELS.md#clin_pt_fdg_face) | 1 | One face mask. |
| [`clin_mr_FVM`](MODEL_LABELS.md#clin_mr_fvm) | 1 | One foreground label named `structure`. |

</details>

**Match the label dictionary to the model.** The right middle lobe is 4 in `clin_ct_lungs`, 11 in `clin_ct_organs` and 33 in `clin_ct_anatomy`. Use the `*_organ_indices.json` saved with your mask for measurements and exports.

Run `moosez -h` for the identifiers in your build. The [model registry](moosez/models.py) lists the download sources for `main`.

### Whole-body CT with `clin_ct_anatomy`

**This model is still being tested.** Evaluate it separately before changing an existing integration.

On first use, MOOSE downloads and verifies [Fabian Isensee’s ENHANCE.PET 1.6k CT checkpoint, label definitions and plans](https://huggingface.co/MIC-DKFZ/nnUNet_enhance-pet-1-6k-ct). The model writes a multilabel NIfTI on the input CT grid. In `clin_CT_anatomy_organ_indices.json`, brain is label 126 and skull is label 127.

[Back to the README](README.md)
