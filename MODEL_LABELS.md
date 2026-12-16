# MOOSE model labels

These tables list foreground IDs and names from each model’s `dataset.json`. Background is 0. For a particular run, use the `*_organ_indices.json` that MOOSE saved with the mask. Capitalization and spelling below follow the model files.

[Return to model selection](MODELS.md#choose-a-ct-model) · [Check the registry](moosez/models.py)

**Whole body and organs**

[`clin_ct_anatomy`](#clin_ct_anatomy) · [`clin_ct_organs`](#clin_ct_organs) · [`clin_ct_fast_organs`](#clin_ct_fast_organs) · [`clin_ct_body`](#clin_ct_body) · [`clin_ct_PUMA`](#clin_ct_puma) · [`clin_ct_PUMA4`](#clin_ct_puma4) · [`clin_ct_digestive`](#clin_ct_digestive)

**Lung lobes, heart and blood vessels**

[`clin_ct_lungs`](#clin_ct_lungs) · [`clin_ct_cardiac`](#clin_ct_cardiac) · [`clin_ct_fast_cardiac`](#clin_ct_fast_cardiac) · [`clin_ct_ALPACA`](#clin_ct_alpaca)

**Peripheral bones, spine, pelvis and ribs**

[`clin_ct_peripheral_bones`](#clin_ct_peripheral_bones) · [`clin_ct_vertebrae`](#clin_ct_vertebrae) · [`clin_ct_fast_vertebrae`](#clin_ct_fast_vertebrae) · [`clin_ct_ribs`](#clin_ct_ribs) · [`clin_ct_all_bones_v1`](#clin_ct_all_bones_v1)

**Muscle, fat and body composition**

[`clin_ct_body_composition`](#clin_ct_body_composition) · [`clin_ct_muscles`](#clin_ct_muscles) · [`clin_ct_fat_old`](#clin_ct_fat_old)

**Face, ears and teeth**

[`clin_ct_dental`](#clin_ct_dental) · [`clin_ct_face`](#clin_ct_face)

**Preclinical CT**

[`preclin_ct_legs`](#preclin_ct_legs)

**FDG PET and T2-weighted MRI**

[`clin_pt_fdg_brain_v1`](#clin_pt_fdg_brain_v1) · [`clin_pt_fdg_face`](#clin_pt_fdg_face) · [`clin_mr_FVM`](#clin_mr_fvm)

## clin_ct_anatomy

**Whole body · 127 foreground labels**

Brain, skull, five lung lobes, heart chambers, vessels, abdominal and pelvic organs, thyroid, muscles, bones, individual ribs and vertebrae. Excludes the trachea.

| ID | Name in the model |
| ---: | --- |
| 1 | `heart_myocardium` |
| 2 | `heart_atrium_left` |
| 3 | `heart_atrium_right` |
| 4 | `heart_ventricle_left` |
| 5 | `heart_ventricle_right` |
| 6 | `aorta` |
| 7 | `iliac_artery_left` |
| 8 | `iliac_artery_right` |
| 9 | `iliac_vena_left` |
| 10 | `iliac_vena_right` |
| 11 | `inferior_vena_cava` |
| 12 | `portal_splenic_vein` |
| 13 | `pulmonary_artery` |
| 14 | `autochthon_left` |
| 15 | `autochthon_right` |
| 16 | `gluteus_maximus_left` |
| 17 | `gluteus_maximus_right` |
| 18 | `gluteus_medius_left` |
| 19 | `gluteus_medius_right` |
| 20 | `gluteus_minimus_left` |
| 21 | `gluteus_minimus_right` |
| 22 | `iliopsoas_left` |
| 23 | `iliopsoas_right` |
| 24 | `adrenal_gland_left` |
| 25 | `adrenal_gland_right` |
| 26 | `bladder` |
| 27 | `gallbladder` |
| 28 | `kidney_left` |
| 29 | `kidney_right` |
| 30 | `liver` |
| 31 | `lung_lower_lobe_left` |
| 32 | `lung_lower_lobe_right` |
| 33 | `lung_middle_lobe_right` |
| 34 | `lung_upper_lobe_left` |
| 35 | `lung_upper_lobe_right` |
| 36 | `pancreas` |
| 37 | `spleen` |
| 38 | `stomach` |
| 39 | `thyroid_left` |
| 40 | `thyroid_right` |
| 41 | `carpal_left` |
| 42 | `carpal_right` |
| 43 | `clavicle_left` |
| 44 | `clavicle_right` |
| 45 | `femur_left` |
| 46 | `femur_right` |
| 47 | `fibula_left` |
| 48 | `fibula_right` |
| 49 | `fingers_left` |
| 50 | `fingers_right` |
| 51 | `humerus_left` |
| 52 | `humerus_right` |
| 53 | `metacarpal_left` |
| 54 | `metacarpal_right` |
| 55 | `metatarsal_left` |
| 56 | `metatarsal_right` |
| 57 | `patella_left` |
| 58 | `patella_right` |
| 59 | `radius_left` |
| 60 | `radius_right` |
| 61 | `scapula_left` |
| 62 | `scapula_right` |
| 63 | `tarsal_left` |
| 64 | `tarsal_right` |
| 65 | `tibia_left` |
| 66 | `tibia_right` |
| 67 | `toes_left` |
| 68 | `toes_right` |
| 69 | `ulna_left` |
| 70 | `ulna_right` |
| 71 | `rib_left_1` |
| 72 | `rib_left_2` |
| 73 | `rib_left_3` |
| 74 | `rib_left_4` |
| 75 | `rib_left_5` |
| 76 | `rib_left_6` |
| 77 | `rib_left_7` |
| 78 | `rib_left_8` |
| 79 | `rib_left_9` |
| 80 | `rib_left_10` |
| 81 | `rib_left_11` |
| 82 | `rib_left_12` |
| 83 | `rib_left_13` |
| 84 | `rib_right_1` |
| 85 | `rib_right_2` |
| 86 | `rib_right_3` |
| 87 | `rib_right_4` |
| 88 | `rib_right_5` |
| 89 | `rib_right_6` |
| 90 | `rib_right_7` |
| 91 | `rib_right_8` |
| 92 | `rib_right_9` |
| 93 | `rib_right_10` |
| 94 | `rib_right_11` |
| 95 | `rib_right_12` |
| 96 | `rib_right_13` |
| 97 | `sternum` |
| 98 | `vertebra_C1` |
| 99 | `vertebra_C2` |
| 100 | `vertebra_C3` |
| 101 | `vertebra_C4` |
| 102 | `vertebra_C5` |
| 103 | `vertebra_C6` |
| 104 | `vertebra_C7` |
| 105 | `vertebra_T1` |
| 106 | `vertebra_T2` |
| 107 | `vertebra_T3` |
| 108 | `vertebra_T4` |
| 109 | `vertebra_T5` |
| 110 | `vertebra_T6` |
| 111 | `vertebra_T7` |
| 112 | `vertebra_T8` |
| 113 | `vertebra_T9` |
| 114 | `vertebra_T10` |
| 115 | `vertebra_T11` |
| 116 | `vertebra_T12` |
| 117 | `vertebra_L1` |
| 118 | `vertebra_L2` |
| 119 | `vertebra_L3` |
| 120 | `vertebra_L4` |
| 121 | `vertebra_L5` |
| 122 | `vertebra_L6` |
| 123 | `hip_left` |
| 124 | `hip_right` |
| 125 | `sacrum` |
| 126 | `brain` |
| 127 | `skull` |

[Back to the model list](#moose-model-labels)

## clin_ct_organs

**Organs · 19 foreground labels**

Adrenal glands, bladder, brain, gallbladder, kidneys, liver, five lung lobes, pancreas, spleen, stomach, thyroid lobes and trachea.

| ID | Name in the model |
| ---: | --- |
| 1 | `adrenal_gland_left` |
| 2 | `adrenal_gland_right` |
| 3 | `bladder` |
| 4 | `brain` |
| 5 | `gallbladder` |
| 6 | `kidney_left` |
| 7 | `kidney_right` |
| 8 | `liver` |
| 9 | `lung_lower_lobe_left` |
| 10 | `lung_lower_lobe_right` |
| 11 | `lung_middle_lobe_right` |
| 12 | `lung_upper_lobe_left` |
| 13 | `lung_upper_lobe_right` |
| 14 | `pancreas` |
| 15 | `spleen` |
| 16 | `stomach` |
| 17 | `thyroid_left` |
| 18 | `thyroid_right` |
| 19 | `trachea` |

[Back to the model list](#moose-model-labels)

## clin_ct_fast_organs

**Organs · fast · 19 foreground labels**

Same 19 labels as `clin_ct_organs`, including the trachea.

| ID | Name in the model |
| ---: | --- |
| 1 | `adrenal_gland_left` |
| 2 | `adrenal_gland_right` |
| 3 | `bladder` |
| 4 | `brain` |
| 5 | `gallbladder` |
| 6 | `kidney_left` |
| 7 | `kidney_right` |
| 8 | `liver` |
| 9 | `lung_lower_lobe_left` |
| 10 | `lung_lower_lobe_right` |
| 11 | `lung_middle_lobe_right` |
| 12 | `lung_upper_lobe_left` |
| 13 | `lung_upper_lobe_right` |
| 14 | `pancreas` |
| 15 | `spleen` |
| 16 | `stomach` |
| 17 | `thyroid_left` |
| 18 | `thyroid_right` |
| 19 | `trachea` |

[Back to the model list](#moose-model-labels)

## clin_ct_body

**Body regions · 4 foreground labels**

Head, body, arms and legs.

| ID | Name in the model |
| ---: | --- |
| 1 | `Legs` |
| 2 | `body` |
| 3 | `head` |
| 4 | `arms` |

[Back to the model list](#moose-model-labels)

## clin_ct_PUMA

**PUMA · 23 foreground labels**

Spleen, kidneys, gallbladder, liver, stomach, pancreas, adrenal glands, lungs, myocardium, four heart chambers, pulmonary artery, aorta, inferior vena cava, esophagus, trachea, digestive tract, brain, skeleton, muscles and bladder.

| ID | Name in the model |
| ---: | --- |
| 1 | `Spleen` |
| 2 | `Kidneys` |
| 3 | `Gallbladder` |
| 4 | `Liver` |
| 5 | `Stomach` |
| 6 | `Pancreas` |
| 7 | `Adrenal_glands` |
| 8 | `Lungs` |
| 9 | `Heart_myocardium` |
| 10 | `Heart_atrium_left` |
| 11 | `Heart_ventricle_left` |
| 12 | `Heart_atrium_right` |
| 13 | `Heart_ventricle_right` |
| 14 | `Pulmonary_artery` |
| 15 | `Aorta` |
| 16 | `Inferior_vena_cava` |
| 17 | `Esophagus` |
| 18 | `Trachea` |
| 19 | `Digestive` |
| 20 | `Brain` |
| 21 | `Skeleton` |
| 22 | `Muscles` |
| 23 | `Bladder` |

[Back to the model list](#moose-model-labels)

## clin_ct_PUMA4

**PUMA4 · 22 foreground labels**

Spleen, kidneys, gallbladder, liver, stomach, pancreas, adrenal glands, lungs, heart, vessels, esophagus, trachea, small bowel, duodenum, colon, brain, skeleton, subcutaneous and visceral fat, muscles, bladder and a filler label.

| ID | Name in the model |
| ---: | --- |
| 1 | `Spleen` |
| 2 | `Kidneys` |
| 3 | `Gallbladder` |
| 4 | `Liver` |
| 5 | `Stomach` |
| 6 | `Pancreas` |
| 7 | `Adrenal Glands` |
| 8 | `Lungs` |
| 9 | `Heart` |
| 10 | `Vessels` |
| 11 | `Esophagus` |
| 12 | `Trachea` |
| 13 | `Small_bowel` |
| 14 | `Duodenum` |
| 15 | `Colon` |
| 16 | `Brain` |
| 17 | `Skeleton` |
| 18 | `Subcutaneous_fat` |
| 19 | `Visceral_fat` |
| 20 | `Muscles` |
| 21 | `Bladder` |
| 22 | `Filler` |

[Back to the model list](#moose-model-labels)

## clin_ct_digestive

**Digestive tract · 4 foreground labels**

Colon, duodenum, esophagus and small bowel.

| ID | Name in the model |
| ---: | --- |
| 1 | `colon` |
| 2 | `duodenum` |
| 3 | `esophagus` |
| 4 | `small_bowel` |

[Back to the model list](#moose-model-labels)

## clin_ct_lungs

**Lung lobes · 5 foreground labels**

Left upper and lower lobes, right upper, middle and lower lobes. The right middle lobe is label 4.

| ID | Name in the model |
| ---: | --- |
| 1 | `lung_upper_lobe_left` |
| 2 | `lung_lower_lobe_left` |
| 3 | `lung_upper_lobe_right` |
| 4 | `lung_middle_lobe_right` |
| 5 | `lung_lower_lobe_right` |

[Back to the model list](#moose-model-labels)

## clin_ct_cardiac

**Heart and vessels · 13 foreground labels**

Myocardium, four heart chambers, aorta, left and right iliac arteries and veins, inferior vena cava, portal and splenic vein region, and pulmonary artery.

| ID | Name in the model |
| ---: | --- |
| 1 | `heart_myocardium` |
| 2 | `heart_atrium_left` |
| 3 | `heart_atrium_right` |
| 4 | `heart_ventricle_left` |
| 5 | `heart_ventricle_right` |
| 6 | `aorta` |
| 7 | `iliac_artery_left` |
| 8 | `iliac_artery_right` |
| 9 | `iliac_vena_left` |
| 10 | `iliac_vena_right` |
| 11 | `inferior_vena_cava` |
| 12 | `portal_splenic_vein` |
| 13 | `pulmonary_artery` |

[Back to the model list](#moose-model-labels)

## clin_ct_fast_cardiac

**Heart and vessels · fast · 13 foreground labels**

Same 13 labels as `clin_ct_cardiac`.

| ID | Name in the model |
| ---: | --- |
| 1 | `heart_myocardium` |
| 2 | `heart_atrium_left` |
| 3 | `heart_atrium_right` |
| 4 | `heart_ventricle_left` |
| 5 | `heart_ventricle_right` |
| 6 | `aorta` |
| 7 | `iliac_artery_left` |
| 8 | `iliac_artery_right` |
| 9 | `iliac_vena_left` |
| 10 | `iliac_vena_right` |
| 11 | `inferior_vena_cava` |
| 12 | `portal_splenic_vein` |
| 13 | `pulmonary_artery` |

[Back to the model list](#moose-model-labels)

## clin_ct_ALPACA

**ALPACA · 6 foreground labels**

Left and right ventricles, pulmonary artery, left and right iliac arteries, and aorta.

| ID | Name in the model |
| ---: | --- |
| 1 | `heart_ventricle_left` |
| 2 | `heart_ventricle_right` |
| 3 | `pulmonary_artery` |
| 4 | `iliac_artery_left` |
| 5 | `iliac_artery_right` |
| 6 | `aorta` |

[Back to the model list](#moose-model-labels)

## clin_ct_peripheral_bones

**Peripheral bones · 31 foreground labels**

Skull plus left and right clavicles, scapulae, humeri, radii, ulnae, carpals, metacarpals, fingers, femora, patellae, tibiae, fibulae, tarsals, metatarsals and toes.

| ID | Name in the model |
| ---: | --- |
| 1 | `carpal_left` |
| 2 | `carpal_right` |
| 3 | `clavicle_left` |
| 4 | `clavicle_right` |
| 5 | `femur_left` |
| 6 | `femur_right` |
| 7 | `fibula_left` |
| 8 | `fibula_right` |
| 9 | `fingers_left` |
| 10 | `fingers_right` |
| 11 | `humerus_left` |
| 12 | `humerus_right` |
| 13 | `metacarpal_left` |
| 14 | `metacarpal_right` |
| 15 | `metatarsal_left` |
| 16 | `metatarsal_right` |
| 17 | `patella_left` |
| 18 | `patella_right` |
| 19 | `radius_left` |
| 20 | `radius_right` |
| 21 | `scapula_left` |
| 22 | `scapula_right` |
| 23 | `skull` |
| 24 | `tarsal_left` |
| 25 | `tarsal_right` |
| 26 | `tibia_left` |
| 27 | `tibia_right` |
| 28 | `toes_left` |
| 29 | `toes_right` |
| 30 | `ulna_left` |
| 31 | `ulna_right` |

[Back to the model list](#moose-model-labels)

## clin_ct_vertebrae

**Vertebrae and pelvis · 28 foreground labels**

C1–C7, T1–T12, L1–L6, left and right hip bones, and sacrum.

| ID | Name in the model |
| ---: | --- |
| 1 | `vertebra_C1` |
| 2 | `vertebra_C2` |
| 3 | `vertebra_C3` |
| 4 | `vertebra_C4` |
| 5 | `vertebra_C5` |
| 6 | `vertebra_C6` |
| 7 | `vertebra_C7` |
| 8 | `vertebra_T1` |
| 9 | `vertebra_T2` |
| 10 | `vertebra_T3` |
| 11 | `vertebra_T4` |
| 12 | `vertebra_T5` |
| 13 | `vertebra_T6` |
| 14 | `vertebra_T7` |
| 15 | `vertebra_T8` |
| 16 | `vertebra_T9` |
| 17 | `vertebra_T10` |
| 18 | `vertebra_T11` |
| 19 | `vertebra_T12` |
| 20 | `vertebra_L1` |
| 21 | `vertebra_L2` |
| 22 | `vertebra_L3` |
| 23 | `vertebra_L4` |
| 24 | `vertebra_L5` |
| 25 | `vertebra_L6` |
| 26 | `hip_left` |
| 27 | `hip_right` |
| 28 | `sacrum` |

[Back to the model list](#moose-model-labels)

## clin_ct_fast_vertebrae

**Vertebrae · fast · 28 foreground labels**

Same 28 labels as `clin_ct_vertebrae`.

| ID | Name in the model |
| ---: | --- |
| 1 | `vertebra_C1` |
| 2 | `vertebra_C2` |
| 3 | `vertebra_C3` |
| 4 | `vertebra_C4` |
| 5 | `vertebra_C5` |
| 6 | `vertebra_C6` |
| 7 | `vertebra_C7` |
| 8 | `vertebra_T1` |
| 9 | `vertebra_T2` |
| 10 | `vertebra_T3` |
| 11 | `vertebra_T4` |
| 12 | `vertebra_T5` |
| 13 | `vertebra_T6` |
| 14 | `vertebra_T7` |
| 15 | `vertebra_T8` |
| 16 | `vertebra_T9` |
| 17 | `vertebra_T10` |
| 18 | `vertebra_T11` |
| 19 | `vertebra_T12` |
| 20 | `vertebra_L1` |
| 21 | `vertebra_L2` |
| 22 | `vertebra_L3` |
| 23 | `vertebra_L4` |
| 24 | `vertebra_L5` |
| 25 | `vertebra_L6` |
| 26 | `hip_left` |
| 27 | `hip_right` |
| 28 | `sacrum` |

[Back to the model list](#moose-model-labels)

## clin_ct_ribs

**Ribs and sternum · 27 foreground labels**

Separate labels for ribs 1–13 on each side and one for the sternum.

| ID | Name in the model |
| ---: | --- |
| 1 | `rib_left_1` |
| 2 | `rib_left_2` |
| 3 | `rib_left_3` |
| 4 | `rib_left_4` |
| 5 | `rib_left_5` |
| 6 | `rib_left_6` |
| 7 | `rib_left_7` |
| 8 | `rib_left_8` |
| 9 | `rib_left_9` |
| 10 | `rib_left_10` |
| 11 | `rib_left_11` |
| 12 | `rib_left_12` |
| 13 | `rib_left_13` |
| 14 | `rib_right_1` |
| 15 | `rib_right_2` |
| 16 | `rib_right_3` |
| 17 | `rib_right_4` |
| 18 | `rib_right_5` |
| 19 | `rib_right_6` |
| 20 | `rib_right_7` |
| 21 | `rib_right_8` |
| 22 | `rib_right_9` |
| 23 | `rib_right_10` |
| 24 | `rib_right_11` |
| 25 | `rib_right_12` |
| 26 | `rib_right_13` |
| 27 | `sternum` |

[Back to the model list](#moose-model-labels)

## clin_ct_all_bones_v1

**Bone groups · 20 foreground labels**

Skull, spine, rib cage, sternum, pelvis, clavicles, scapulae, humeri, radii, ulnae, carpals, metacarpals, fingers, femora, patellae, tibiae, fibulae, tarsals, metatarsals and toes.

| ID | Name in the model |
| ---: | --- |
| 1 | `carpal` |
| 2 | `clavicle` |
| 3 | `femur` |
| 4 | `fibula` |
| 5 | `humerus` |
| 6 | `metacarpal` |
| 7 | `metatarsal` |
| 8 | `patella` |
| 9 | `pelvis` |
| 10 | `fingers` |
| 11 | `radius` |
| 12 | `ribcage` |
| 13 | `scapula` |
| 14 | `skull` |
| 15 | `spine` |
| 16 | `sternum` |
| 17 | `tarsal` |
| 18 | `tibia` |
| 19 | `toes` |
| 20 | `ulna` |

[Back to the model list](#moose-model-labels)

## clin_ct_body_composition

[See body composition at L3](MODELS.md#body-composition-at-l3)

**Body composition at L3 · 3 foreground labels**

Skeletal muscle, subcutaneous fat and visceral fat. Uses `clin_ct_fast_vertebrae` to find the lumbar region. The output covers L3.

| ID | Name in the model |
| ---: | --- |
| 1 | `skeletal_muscle` |
| 2 | `subcutaneous_fat` |
| 3 | `visceral_fat` |

[Back to the model list](#moose-model-labels)

## clin_ct_muscles

**Paired muscles · 10 foreground labels**

Left and right deep back muscles, gluteus maximus, medius and minimus, and iliopsoas.

| ID | Name in the model |
| ---: | --- |
| 1 | `autochthon_left` |
| 2 | `autochthon_right` |
| 3 | `gluteus_maximus_left` |
| 4 | `gluteus_maximus_right` |
| 5 | `gluteus_medius_left` |
| 6 | `gluteus_medius_right` |
| 7 | `gluteus_minimus_left` |
| 8 | `gluteus_minimus_right` |
| 9 | `iliopsoas_left` |
| 10 | `iliopsoas_right` |

[Back to the model list](#moose-model-labels)

## clin_ct_fat_old

**Legacy tissue model · 8 foreground labels**

Spinal cord, skeletal muscle, subcutaneous, visceral and thoracic fat, eyes, testicles and prostate.

| ID | Name in the model |
| ---: | --- |
| 1 | `spinal_chord` |
| 2 | `skeletal_muscle` |
| 3 | `subcutaneous_fat` |
| 4 | `visceral_fat` |
| 5 | `thoracic_fat` |
| 6 | `eyes` |
| 7 | `testicles` |
| 8 | `prostate` |

[Back to the model list](#moose-model-labels)

## clin_ct_dental

**Dental anatomy · 5 foreground labels**

Upper skull, mandible, upper and lower teeth, and mandibular canal.

| ID | Name in the model |
| ---: | --- |
| 1 | `Upper Skull` |
| 2 | `Mandible` |
| 3 | `Upper Teeth` |
| 4 | `Lower Teeth` |
| 5 | `Mandibular canal` |

[Back to the model list](#moose-model-labels)

## clin_ct_face

**Face and ears · 2 foreground labels**

Face and external ear.

| ID | Name in the model |
| ---: | --- |
| 1 | `face` |
| 2 | `external_ear` |

[Back to the model list](#moose-model-labels)

## preclin_ct_legs

**Leg muscles · 2 foreground labels**

Right and left leg muscle groups.

| ID | Name in the model |
| ---: | --- |
| 1 | `right_leg_muscle` |
| 2 | `left_leg_muscle` |

[Back to the model list](#moose-model-labels)

## clin_pt_fdg_brain_v1

**FDG PET · brain · 83 foreground labels**

Cortical and subcortical regions, cerebellum, brainstem, ventricles and corpus callosum.

| ID | Name in the model |
| ---: | --- |
| 1 | `R-Hippocampus` |
| 2 | `L-Hippocampus` |
| 3 | `R-Amygdala` |
| 4 | `L-Amygdala` |
| 5 | `R-Anterior-temporal-lobe-medial-part` |
| 6 | `L-Anterior-temporal-lobe-medial-part` |
| 7 | `R-Anterior-temporal-lobe-lateral-part` |
| 8 | `L-Anterior-temporal-lobe-lateral-part` |
| 9 | `R-Parahippocampal-and-ambient-gyri` |
| 10 | `L-Parahippocampal-and-ambient-gyri` |
| 11 | `R-Superior-temporal-gyrus-posterior-part` |
| 12 | `L-Superior-temporal-gyrus-posterior-part` |
| 13 | `R-Middle and inferior temporal gyrus` |
| 14 | `L-Middle and inferior temporal gyrus` |
| 15 | `R-Fusiform gyrus` |
| 16 | `L-Fusiform gyrus` |
| 17 | `R-Cerebellum` |
| 18 | `L-Cerebellum` |
| 19 | `Brainstem` |
| 20 | `L-Insula` |
| 21 | `R-Insula` |
| 22 | `L-Lateral remainder of occipital lobe` |
| 23 | `R-Lateral remainder of occipital lobe` |
| 24 | `L-Cingulate gyrus gyrus cinguli anterior part` |
| 25 | `R-Cingulate gyrus gyrus cinguli anterior part` |
| 26 | `L-Cingulate gyrus gyrus cinguli posterior part` |
| 27 | `R-Cingulate gyrus gyrus cinguli posterior part` |
| 28 | `L-Middle frontal gyrus` |
| 29 | `R-Middle frontal gyrus` |
| 30 | `L-Posterior temporal lobe` |
| 31 | `R-Posterior temporal lobe` |
| 32 | `L-Inferiolateral remainder of parietal lobe` |
| 33 | `R-Inferiolateral remainder of parietal lobe` |
| 34 | `L-Caudate nucleus` |
| 35 | `R-Caudate nucleus` |
| 36 | `L-Nucleus accumbens` |
| 37 | `R-Nucleus accumbens` |
| 38 | `L-Putamen` |
| 39 | `R-Putamen` |
| 40 | `L-Thalamus` |
| 41 | `R-Thalamus` |
| 42 | `L-Pallidum` |
| 43 | `R-Pallidum` |
| 44 | `Corpus callosum` |
| 45 | `R-Lateral ventricle excluding temporal horn` |
| 46 | `L-Lateral ventricle excluding temporal horn` |
| 47 | `R-Lateral ventricle, temporal horn` |
| 48 | `L-Lateral ventricle, temporal horn` |
| 49 | `Third ventricle` |
| 50 | `L-Precentral gyrus` |
| 51 | `R-Precentral gyrus` |
| 52 | `L-Straight gyrus` |
| 53 | `R-Straight gyrus` |
| 54 | `L-Anterior orbital gyrus` |
| 55 | `R-Anterior orbital gyrus` |
| 56 | `L-Inferior frontal gyrus` |
| 57 | `R-Inferior frontal gyrus` |
| 58 | `L-Superior frontal gyrus` |
| 59 | `R-Superior frontal gyrus` |
| 60 | `L-Postcentral gyrus` |
| 61 | `R-Postcentral gyrus` |
| 62 | `L-Superior parietal gyrus` |
| 63 | `R-Superior parietal gyrus` |
| 64 | `L-Lingual gyrus` |
| 65 | `R-Lingual gyrus` |
| 66 | `L-Cuneus` |
| 67 | `R-Cuneus` |
| 68 | `L-Medial orbital gyrus` |
| 69 | `R-Medial orbital gyrus` |
| 70 | `L-Lateral orbital gyrus` |
| 71 | `R-Lateral orbital gyrus` |
| 72 | `L-Posterior orbital gyrus` |
| 73 | `R-Posterior orbital gyrus` |
| 74 | `L-Substantia nigra` |
| 75 | `R-Substantia nigra` |
| 76 | `L-Subgenual frontal cortex` |
| 77 | `R-Subgenual frontal cortex` |
| 78 | `L-Subcallosal area` |
| 79 | `R-Subcallosal area` |
| 80 | `L-Pre-subgenual frontal cortex` |
| 81 | `R-Pre-subgenual frontal cortex` |
| 82 | `L-Superior temporal gyrus anterior part` |
| 83 | `R-Superior temporal gyrus anterior part` |

[Back to the model list](#moose-model-labels)

## clin_pt_fdg_face

**FDG PET · face · 1 foreground label**

One face mask.

| ID | Name in the model |
| ---: | --- |
| 1 | `face` |

[Back to the model list](#moose-model-labels)

## clin_mr_FVM

**T2-weighted MRI · 1 foreground label**

One foreground label named `structure`.

| ID | Name in the model |
| ---: | --- |
| 1 | `structure` |

[Back to the model list](#moose-model-labels)

## Unverified registry entry

`preclin_mr_all` appears in the registry under MRI, but its checkpoint declares a CT input channel. Its intended input requires confirmation. We exclude it from the supported models above.
