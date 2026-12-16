Input folders and filenames
===========================

Subject folders
---------------

Run ``moosez -d subjects -m clin_ct_lungs`` from the directory containing
``subjects``. Use a writable copy of the input data. MOOSE converts DICOM
to NIfTI and writes results inside each subject directory.

.. code-block:: text

   subjects/
   ├── S01/
   │   └── CT/
   │       ├── 0001.dcm
   │       └── 0002.dcm
   └── S02/
       └── CT_S02.nii.gz

* For DICOM, put each series in its own folder. For the lung model above,
  select the CT component of a PET/CT study.
* For NIfTI, put the file directly in the subject directory. MOOSE skips
  subjects without a matching input.
* Results go into a timestamped ``moosez-…`` directory under the subject.

.. _supported-inputs:

Supported modalities and filenames
----------------------------------

Match the image to the model. In subject mode (``-d``), MOOSE uses the
start of the NIfTI filename to select each input.

* **CT** — use ``CT_S01.nii.gz`` for models such as ``clin_ct_lungs``
  and ``clin_ct_organs``.
* **FDG PET** — use ``PT_FDG_S01.nii.gz`` for ``clin_pt_fdg_brain_v1``
  (brain regions) or ``clin_pt_fdg_face`` (face).
* **T2-weighted MRI** — use ``MR_S01.nii.gz`` for ``clin_mr_FVM``.
  This model outputs a single foreground label.

Direct image files
------------------

Use ``-i`` with ``-o`` for ``.nii.gz``, ``.nii``, ``.mha`` or ``.nrrd`` images.
Each selected model receives every image. MOOSE reads the top level of the
specified directory. Group images by model input type and choose distinct
filename stems. No filename prefix is required in this mode.
