Install MOOSE
=============

**MOOSE runs on CPU and GPU.** The same Python command works on CPU,
NVIDIA GPUs with CUDA and Apple silicon GPUs with MPS. MOOSE checks for
CUDA first, then MPS, then CPU.

Try the small chest CT included in the repository. The first run downloads
the organ model (about 0.5 GB) and creates a mask and a label dictionary.

**Used 3.2.2 before?** Four CT models could reverse left and right.
Read :doc:`upgrading` and :ref:`model-cache` before running 4.0.1.

.. _install-python:

Install with Python
-------------------

Use uv to get Python 3.13, create a virtual environment and install MOOSE
with nnU-Net 2.9.0 from PyPI. The first run needs internet access and
several GB of storage. Start in a writable folder.
For Docker, :ref:`skip to the container instructions <install-docker>`.

macOS and Linux
~~~~~~~~~~~~~~~

Skip the first block if ``uv --version`` works.

.. code-block:: bash

   curl -LsSf https://astral.sh/uv/install.sh | sh
   export PATH="$HOME/.local/bin:$PATH"

.. code-block:: bash

   mkdir moose-demo
   cd moose-demo
   uv venv --python 3.13
   source .venv/bin/activate
   uv pip install moosez==4.0.1
   curl -fL https://raw.githubusercontent.com/ENHANCE-PET/MOOSE/main/examples/ct/CT_CPTAC_SAR.nii.gz -o CT_CPTAC_SAR.nii.gz
   moosez -i CT_CPTAC_SAR.nii.gz -o results -m clin_ct_organs

Windows PowerShell
~~~~~~~~~~~~~~~~~~

If ``uv --version`` fails, run this command and reopen PowerShell.

.. code-block:: powershell

   winget install --id=astral-sh.uv -e

.. code-block:: powershell

   mkdir moose-demo
   cd moose-demo
   uv venv --python 3.13
   uv pip install --python .venv\Scripts\python.exe moosez==4.0.1
   curl.exe -fL https://raw.githubusercontent.com/ENHANCE-PET/MOOSE/main/examples/ct/CT_CPTAC_SAR.nii.gz -o CT_CPTAC_SAR.nii.gz
   .\.venv\Scripts\moosez.exe -i CT_CPTAC_SAR.nii.gz -o results -m clin_ct_organs

Other installation options
~~~~~~~~~~~~~~~~~~~~~~~~~~

If you use pip, run ``python -m pip install moosez==4.0.1`` in a fresh
Python 3.11–3.14 environment, then use the last two lines for your system.

On NVIDIA GPUs, 4.0.1 skips automatic compilation if the required compilers
or Python headers are missing. GPU streaming stays enabled. Docker disables
compilation by default. To bypass a broken compiler installation on Linux,
run ``export nnUNet_compile=false`` before starting MOOSE.
See the `compiler setup and batch FAQ <https://github.com/ENHANCE-PET/MOOSE/blob/main/FAQ.md#can-i-run-large-batches-on-an-nvidia-gpu>`_.

.. _first-result:

Check your first result
-----------------------

Look for **All predictions done!** and the following files inside ``moose-demo``.
You will also see log files.

.. code-block:: text

   results/
   ├── clin_CT_organs_segmentation_CT_CPTAC_SAR.nii.gz
   ├── clin_CT_organs_organ_indices.json
   └── MOOSE_information.json

Open ``CT_CPTAC_SAR.nii.gz`` in a NIfTI viewer. Load the segmentation
as an overlay and look up its values in ``clin_CT_organs_organ_indices.json``.
The sample covers only the chest, so only some labels will be present.
The ``accelerator`` field in ``MOOSE_information.json`` reports ``cpu``,
``cuda`` (NVIDIA GPU) or ``mps`` (Apple GPU).

To try your own CT, put ``chest.nii.gz`` in the ``moose-demo`` folder and run
the following command there. In a new macOS or Linux terminal, activate
the environment again with ``source .venv/bin/activate``. In PowerShell,
use ``.\.venv\Scripts\moosez.exe`` in place of ``moosez``.

.. code-block:: bash

   moosez -i chest.nii.gz -o chest-results -m clin_ct_lungs

For DICOM use :doc:`conventions`. See :doc:`usage_guide` for models,
multiple scans and Python examples.

.. _install-docker:

Run with Docker
---------------

**Linux x86-64.** Use the 4.0.1 image on CPU or NVIDIA GPU.
Pin the version for deployments and record the digest printed by Docker.

.. code-block:: bash

   docker pull lalithshiyam/moosez:4.0.1
   docker run --rm lalithshiyam/moosez:4.0.1 -h

In an empty folder, use curl to download the example CT. For NVIDIA,
install the NVIDIA Container Toolkit and add ``--gpus all`` immediately
after ``docker run --rm``. Check the :ref:`output files <first-result>`.

.. code-block:: bash

   mkdir -p input results models
   curl -fL https://raw.githubusercontent.com/ENHANCE-PET/MOOSE/main/examples/ct/CT_CPTAC_SAR.nii.gz -o input/CT_CPTAC_SAR.nii.gz
   docker run --rm \
     -v "$PWD/input:/input:ro" \
     -v "$PWD/results:/output" \
     -v "$PWD/models:/usr/local/models" \
     lalithshiyam/moosez:4.0.1 -i /input -o /output -m clin_ct_organs

**Building from source?** Choose CPU or NVIDIA GPU below. For Apple GPU acceleration, use
:ref:`native Python on macOS <install-python>`.

Use Git and Docker with Linux containers. In a macOS or Linux terminal,
choose one block below. If you already have the current ``main`` checkout,
start there and skip the first two lines. The ``source`` target installs the
local checkout inside the image. The default ``release`` target is for the release
workflow.

Docker on CPU
~~~~~~~~~~~~~

.. code-block:: bash

   git clone --depth 1 https://github.com/ENHANCE-PET/MOOSE.git
   cd MOOSE
   mkdir -p results models
   docker build --target source --build-arg CPU_ONLY=1 -t moosez:source-cpu .
   docker run --rm \
     -v "$PWD/examples/ct:/input:ro" \
     -v "$PWD/results:/output" \
     -v "$PWD/models:/usr/local/models" \
     moosez:source-cpu -i /input -o /output -m clin_ct_organs

Docker on NVIDIA GPUs
~~~~~~~~~~~~~~~~~~~~~

Use a Linux host with a compatible NVIDIA driver and the
`NVIDIA Container Toolkit <https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html>`_.

.. code-block:: bash

   git clone --depth 1 https://github.com/ENHANCE-PET/MOOSE.git
   cd MOOSE
   mkdir -p results models
   docker build --target source -t moosez:source .
   docker run --rm --gpus all \
     -v "$PWD/examples/ct:/input:ro" \
     -v "$PWD/results:/output" \
     -v "$PWD/models:/usr/local/models" \
     moosez:source -i /input -o /output -m clin_ct_organs

Results and other scans
~~~~~~~~~~~~~~~~~~~~~~~

Look for the :ref:`example output files <first-result>` in the host
``results`` folder. For NVIDIA,
verify that ``accelerator`` reports ``cuda``. Docker reads the input folder
without modifying it. Keep the ``models`` mount across runs to reuse the
downloaded files.

To process other NIfTI scans, repeat the ``docker run`` command with your
input folder in place of ``$PWD/examples/ct`` and a fresh output folder.
For DICOM, mount a writable working copy of the :doc:`subject folders
<conventions>`. This CPU example writes results inside each subject folder.

.. code-block:: bash

   docker run --rm \
     -v "$PWD/subjects:/subjects" \
     -v "$PWD/models:/usr/local/models" \
     moosez:source-cpu -d /subjects -m clin_ct_lungs

Installation help
-----------------

* **pip cannot find nnunetv2.** Use Python 3.11–3.14 and check that
  your package index includes nnunetv2 2.9.0. Upgrade pip in a fresh
  environment and run ``python -m pip install moosez==4.0.1``.
* **The CLI does not recognize -i.** Check that ``moosez -h`` lists
  ``clin_ct_anatomy``. The published 3.2.2 release predates these examples.
* **You need a specific CUDA build.** Install a compatible
  `PyTorch <https://pytorch.org/get-started/locally/>`_ in the new environment
  before the MOOSE install command. See the
  `troubleshooting guide <https://github.com/ENHANCE-PET/MOOSE/blob/main/FAQ.md>`_
  for more checks.

.. _model-cache:

Reuse a model cache
-------------------

The 25 model identifiers from 3.2.2 still use the same download URLs and
dataset folder names. MOOSE can reuse a matching cache. When selected,
``clin_ct_anatomy`` downloads its own checkpoint and plans. Some models also
need a second model to locate a region of interest. The ENHANCE.PET training
dataset is optional and separate from inference weights.

**Find the old cache.** Before removing your previous Python environment,
activate it, leave the source checkout and run the following command.

.. code-block:: bash

   python -c "from moosez.system import MODELS_DIRECTORY_PATH; print(MODELS_DIRECTORY_PATH)"

**Keep the complete directory.** If the printed path is inside the old
environment, copy ``nnunet_trained_models`` to a persistent location. Keep
each dataset folder intact. A missing or mismatched ``model_version.json``
can cause MOOSE to replace a legacy dataset folder. Keep custom weights
backed up separately.

.. code-block:: text

   models/                             Docker mounts this folder
   └── nnunet_trained_models/          Python points here
       └── Dataset333_HMS3dlungs/
           ├── model_version.json
           └── ...                     plans, label definitions and weights

**Connect the new environment.** In your new Python environment, set the path
before starting MOOSE. Adjust the examples to match your location. Save this
variable in your shell profile or service configuration to reuse it across sessions.

.. code-block:: bash

   export MOOSE_MODELS_DIR="$HOME/models/nnunet_trained_models"

.. code-block:: powershell

   $env:MOOSE_MODELS_DIR = "$HOME\models\nnunet_trained_models"

For Docker, mount the parent folder at ``/usr/local/models`` on every run.
The image sets ``MOOSE_MODELS_DIR`` to ``/usr/local/models/nnunet_trained_models``.

**Prepare for offline use.** The ``-md`` command uses the same cache as inference,
including a custom ``MOOSE_MODELS_DIR``. It also fetches required helper models.
For example, ``clin_ct_body_composition`` uses ``clin_ct_fast_vertebrae`` to
locate L3. For a separate export root,
``-md-out /path/to/cache`` writes under
``/path/to/cache/models/nnunet_trained_models``. Point ``MOOSE_MODELS_DIR``
at that nested directory for inference.

.. code-block:: bash

   moosez -md clin_ct_organs clin_ct_lungs

For Docker, use the same mount during download and inference. Once the weights
are present, repeat the bundled example with networking disabled. Any additional
models required for your own workflow must also be present before going offline.

.. code-block:: bash

   docker run --rm -v "$PWD/models:/usr/local/models" \
     moosez:source-cpu -md clin_ct_organs clin_ct_lungs
   docker run --rm --network none \
     -v "$PWD/examples/ct:/input:ro" \
     -v "$PWD/results:/output" \
     -v "$PWD/models:/usr/local/models:ro" \
     moosez:source-cpu -i /input -o /output -m clin_ct_organs
