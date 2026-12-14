MOOSE 2.0: How to Harness Its Power
===================================

Command-Line Mastery
---------------------

Engage with MOOSE 2.0's command-line tool effortlessly. The tool requires the directory containing your images and the desired segmentation model.

.. code-block:: bash

   moosez -d <path_to_image_dir> -m <model_name>

Select a model with ``-m``. Use ``clin_ct_anatomy`` for 127 structures or
``clin_ct_organs`` for 19 organs including the trachea. Subject-folder runs
write volume and intensity tables by default. Use ``--no-statistics`` to skip them.

For direct image input, use ``-i`` with a single output folder. Add ``-s`` to write statistics.

.. code-block:: bash

   moosez -i <image_files_or_folders> -o <output_dir> -m <model_name>

For guidance:

.. code-block:: bash

   moosez -h

Library Integration
-------------------

Incorporate MOOSE 2.0 into your Python projects:

.. code-block:: python

   from moosez import moose
   moose(input_file, model_name, output_dir, accelerator)
