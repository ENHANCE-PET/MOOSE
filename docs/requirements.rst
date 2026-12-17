System requirements
===================

For MOOSE 4.0.0, choose one of the following setups.

* **Python** on Linux, macOS or Windows with Python 3.11 or newer and pip.
  The example uses curl to download the sample CT.
* **Docker** with Linux containers. Pull the prebuilt image for Linux x86-64
  or use Git to build from source. Both include Python and inference dependencies.

MOOSE supports **CPU and GPU inference**. Choose the setup for your hardware.

* **CPU** — use native Python or the CPU Docker image.
* **NVIDIA GPU** — use a CUDA-enabled PyTorch build or the GPU Docker
  image with the NVIDIA Container Toolkit and ``--gpus all``.
* **Apple silicon GPU** — use native Python on macOS with MPS.

Memory and disk use depend on the input volume and the models selected.

Installation and first-time model downloads need network access. Keep the
model cache and output directories writable while preparing the environment.
For offline runs, see :ref:`model-cache`.

Continue to :doc:`installation`.
