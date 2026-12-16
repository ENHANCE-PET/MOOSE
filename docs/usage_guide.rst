Run MOOSE
=========

Command line
------------

Select at least one model with ``-m``. Match the :ref:`image type <supported-inputs>`
to the task. Run ``moosez -h`` to see the registered identifiers.
The models use different label IDs. Read the corresponding
``*_organ_indices.json`` for the mapping.

Browse the `model selector <https://github.com/ENHANCE-PET/MOOSE/blob/main/MODELS.md#available-segmentation-models>`_
for 21 clinical CT models, one preclinical CT model, two FDG PET models
and one T2-weighted MRI model. The `label reference <https://github.com/ENHANCE-PET/MOOSE/blob/main/MODEL_LABELS.md>`_
lists every foreground ID and name by model.

**One scan.** Provide a file and an output folder. Add ``-s`` to request
volume and intensity tables, or ``-sl`` for individual masks.

.. code-block:: bash

   moosez -i ct.nii.gz -o results -m clin_ct_anatomy -s

**DICOM or NIfTI subjects.** Use :doc:`conventions` to organize the input.
For subjects, MOOSE writes statistics by default. Use ``--no-statistics`` to
skip them.

.. code-block:: bash

   moosez -d subjects -m clin_ct_lungs
   moosez -d subjects -m clin_ct_organs clin_ct_ribs --no-statistics

If two models predict the same structure, the last model in the command
supplies its shared ``-sl`` file. Each model retains its own multilabel mask.
Check the exit status and ``MOOSE_information.json`` for prediction failures.

Python API
----------

Run the example from the source checkout after :doc:`installation`.
Both ``moose()`` and ``MoosePredictor`` choose the device automatically.
To choose a supported device yourself, pass ``accelerator="cpu"``,
``accelerator="cuda"`` or ``accelerator="mps"``.

.. code-block:: python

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

``moose()`` returns lists of segmentations and corresponding models. Supply
a path string for file output or a SimpleITK image to retain spatial metadata
in memory. A NumPy array with spacing is interpreted as RAS, with axes
``(z, y, x)`` and spacing ``(x, y, z)``.

For repeated inference, ``MoosePredictor`` loads the models once.

.. code-block:: python

   from moosez import MoosePredictor

   if __name__ == "__main__":
       with MoosePredictor(["clin_ct_organs"]) as predictor:
           results = predictor.predict(["ct_1.nii.gz", "ct_2.nii.gz"])
       print(results[0]["clin_ct_organs"].GetSize())
