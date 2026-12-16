.. _upgrading:

Upgrading from 3.2.2
====================

**Review prior results** from ``clin_ct_lungs``, ``clin_ct_fast_cardiac``,
``clin_ct_ALPACA`` and ``clin_ct_PUMA``. MOOSE previously supplied these four
models with the left–right axis reversed relative to their training data.
The streaming preview on ``main`` corrects the input orientation and restores
the mask to the source grid. Rerun affected images from the originals.
Exchanging label names cannot recover missing lobe boundaries.

What should I change?
---------------------

* **I run MOOSE on my scans.** Keep your model weights and existing
  ``moosez -d subjects -m …`` commands. Review the four models above and
  compare measurements on representative cases before combining results.
* **I maintain a viewer or DICOM exporter.** Check which label fields your
  converter uses. If you supply your own mappings, verify the model, label
  values and patient sides in the final display. If you parse ``SNOMED``,
  update the reader as shown below.
* **I run a service or batch pipeline.** Verify installation, return codes,
  output paths, statistics and model order. Check for imports of removed
  modules before deploying the new environment.

Install alongside the old build
-------------------------------

1. Preserve the old environment, image ID, configuration and a copy of the
   model cache. All 25 existing model IDs retain their dataset folders and
   download URLs. Copy the full ``nnunet_trained_models`` folder, including
   ``model_version.json`` in each legacy dataset. A missing or mismatched
   version file can trigger replacement of that dataset.
2. Follow the ``main`` branch
   `installation instructions <https://github.com/ENHANCE-PET/MOOSE#install-with-python>`_
   in a new folder. For Python use ``python -m pip install -r requirements.txt .``
   to include the tested Git revision of nnU-Net. For Docker, pull the
   :ref:`preview image <install-docker>` or build the ``source`` target. The published ``moosez==3.2.2`` predates this correction.
3. Before prediction, point ``MOOSE_MODELS_DIR`` at the folder containing
   the ``Dataset…`` folders. For Docker, mount its parent at ``/usr/local/models``.
   See the `cache examples <https://github.com/ENHANCE-PET/MOOSE/blob/main/UPGRADING.md#reuse-model-weights>`_.
4. Save ``git rev-parse HEAD`` from the build checkout and the image ID for
   containers. Both builds can display 3.2.2. In the new environment
   ``moosez -h`` lists ``-i`` and ``clin_ct_anatomy``. Run the old and new builds
   in separate output directories.

Label dictionaries and DICOM SEG
--------------------------------

Use the ``*_organ_indices.json`` written by the selected model. Mask value
0 remains background. It is omitted from the new dictionary. JSON keys are
strings, while ``Model.organ_indices`` uses integers in Python.

For example, the right middle lobe is label 4 in ``clin_ct_lungs``, 11 in
``clin_ct_organs`` and 33 in ``clin_ct_anatomy``. Switching to
``clin_ct_anatomy`` selects a separate 127-structure model with its own
download. It is still being tested. It includes brain and skull and excludes the trachea.

**Before** — ``clin_ct_lungs``, entry ``organ_indices["1"]`` in 3.2.2.

.. code-block:: json

   {
     "name": "lung_upper_lobe_left",
     "SNOMED": {"ID": "44714003", "name": "Upper lobe of left lung"}
   }

**Now** — the same entry, showing the type and modifier fields only.

.. code-block:: json

   {
     "name": "lung_upper_lobe_left",
     "SNOMED": {
       "SegmentedPropertyTypeCodeSequence": {
         "CodingSchemeDesignator": "SCT",
         "CodeValue": "45653009",
         "CodeMeaning": "Upper lobe of lung"
       },
       "SegmentedPropertyTypeModifierCodeSequence": {
         "CodingSchemeDesignator": "SCT",
         "CodeValue": "7771000",
         "CodeMeaning": "Left"
       }
     }
   }

* Preserve the category, type and any supplied modifiers in your exporter.
  Both upper lobes use ``45653009``. The modifier distinguishes left
  (``7771000``) from right (``24028007``). Using the type alone merges the two.
* In the MOOSE JSON each populated sequence is a code object. A modifier may
  be ``null``. The right middle lobe already encodes the side in ``72481006``.
  Some structures have no ``SNOMED`` field. Flag missing mappings for review
  if your exporter needs them. Never infer the side from screen position.
* Test with the unmodified JSON produced by your installed build. Manually
  supplying codes during testing can hide an incompatible reader.

Python and automation
---------------------

**Python callers.** Keep ``from moosez import moose``. The call returns
two lists containing the masks and corresponding models. For spatial
metadata, pass a file path or SimpleITK image. An array with spacing assumes
RAS orientation, array order ``(z, y, x)`` and spacing ``(x, y, z)``.

Replace imports of ``moosez.predict``, ``moosez.workflows``,
``moosez.nnUNet_custom_trainer`` or ``moose_subject``. Use ``moose()`` for
one image, ``MoosePredictor`` for repeated predictions, or the CLI for
subject folders. See the `Python examples <https://github.com/ENHANCE-PET/MOOSE/blob/main/USAGE.md#python-api>`_.

**Batch jobs.** Check the process exit code and reconcile requested cases
and models with saved results. Prediction failures can leave valid masks
on disk and still produce a nonzero exit code. Read ``MOOSE_information.json``
after the process finishes. The following paths refer to fields in that file.

* **Subject folders** (``-d``). Read ``models.<id>.segmentation_file`` in
  each subject's record and check ``failed_models``. CSVs are on by default.
* **Direct files** (``-i`` with ``-o``). Under ``models.<id>``, look for
  ``cases.<stem>.segmentation_file`` and check ``failed_cases``. Use distinct
  filename stems and add ``-s`` for CSVs.

Container paths refer to mounted directories.

**Scheduling and reporting**

* Each model runs once in request order. When models share a structure
  name, the last supplies the shared ``-sl`` mask. Each keeps its own
  multilabel file. Use separate runs if you need both individual masks.
* ``-herd N`` now uses N GPUs with one process per GPU. ``-b`` writes one
  benchmark row for the whole run. Update per-subject reporting accordingly.

Before switching a deployment
-----------------------------

1. Run a known full chest CT through the actual input path, including any
   in-memory array conversion. The small bundled chest CT tests installation
   only. Compare the mask and source in patient coordinates, including
   spacing, origin and direction. Check both lungs on axial, coronal and
   sagittal views.
2. On a reference case with usual anatomy, confirm that the middle lobe is
   on the patient's right, with three right and two left lobes. Compare
   the native mask, exported SEG and final viewer overlay. If only the
   exported or displayed result differs, inspect that conversion or import.
3. Compare representative measurements and CSVs. Streaming resamples
   network scores before assigning labels, so some boundaries and volumes
   can change even with identical weights.
4. In a test job, include an unreadable input alongside a valid scan.
   Verify that automation catches the failure and keeps the successful
   result separate. Retain the previous environment until these checks pass.

See the `changelog <https://github.com/ENHANCE-PET/MOOSE/blob/main/CHANGELOG.md>`_
for the complete list of removed helpers and other changes.
