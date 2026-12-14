Installation Guide for MOOSE
============================

Prerequisites
-------------
- **Python:** Version 3.11 or higher for the source checkout.
- **pip:** The Python package manager.

Installing via pip
------------------
Simplify your installation process with pip:

.. code-block:: bash

   pip install moosez

Building from Source
--------------------
For those who prefer to get hands-on:

1. Clone the MOOSE repository:

.. code-block:: bash

   git clone https://github.com/ENHANCE-PET/MOOSE.git

2. Navigate to the MOOSE directory:

.. code-block:: bash

   cd MOOSE

3. Install MOOSE and the pinned upstream nnU-Net revision. Use this checkout to run the published
   127-structure anatomy checkpoint while nnU-Net 2.9.0 awaits publication to PyPI.

.. code-block:: bash

   python -m pip install -r requirements.txt .

Encountering Hurdles?
---------------------
For any roadblocks, the MOOSE community is here to help. Visit our [GitHub repository](https://github.com/LalithShiyam/MOOSE/) for assistance and further resources.
