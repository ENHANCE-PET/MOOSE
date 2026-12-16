About MOOSE
===========

MOOSE segments anatomical structures in 3D medical images. It writes a mask on
the image grid and a dictionary that maps each label to a structure. LMU
Munich maintains the project.

Choose a model for your :ref:`image type and task <supported-inputs>`. For CT, use
``clin_ct_lungs`` for lung lobes or ``clin_ct_organs`` for the organ set
that includes the trachea. For a PET/CT study, give these models the CT
series. Use the command line for a single scan or a collection of studies.
Use the Python API to work with images in memory.

These pages describe the streaming preview on the ``main`` branch.
Existing users should review the :ref:`upgrade notes <upgrading>` for changes
to lung laterality, DICOM label metadata and batch processing.

Start with :doc:`installation` to run the bundled CT example in Python or Docker.
