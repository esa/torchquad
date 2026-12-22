.. _contributing:

Contributing
================

The project is open to community contributions. Feel free to open an `issue <https://github.com/esa/torchquad/issues>`_ 
or write us an `email <https://torchquad.readthedocs.io/en/main/contact.html#feedback>`_ if you would like to discuss a problem or idea first.

If you want to contribute, please 

1. Fork the project on `GitHub <https://github.com/esa/torchquad>`_. 
2. Get the most up-to-date code by following this quick guide for installing *torchquad* from source:

a. Get `miniconda <https://docs.conda.io/en/latest/miniconda.html>`_ or similar
b. Clone the repo

   .. code-block:: bash

      git clone https://github.com/esa/torchquad.git

c. Set up the environment. ``environment_all_backends.yml`` creates a conda environment called ``torchquad`` with all four numerical backends (CPU builds); the base ``environment.yml`` installs none of them. Then install *torchquad* itself in editable mode together with the development tools.

   .. code-block:: bash

      conda env create -f environment_all_backends.yml
      conda activate torchquad
      pip install -e ".[dev]"

   Without conda, ``pip install -e ".[dev,docs,all]"`` installs the same backends and tools. On Linux it installs the CUDA build of PyTorch; for the CPU build, first run ``pip install torch --index-url https://download.pytorch.org/whl/cpu``. For GPU builds of the backends, see :ref:`installation`.

Once the installation is done, then you are ready to contribute. 
Please note that PRs should be created from and into the ``develop`` branch. For each release the develop branch is merged into main.

3. Create your Feature Branch: ``git checkout -b feature/AmazingFeature``
4. Commit your Changes: ``git commit -m 'Add some AmazingFeature'``
5. Push to the Branch: ``git push origin feature/AmazingFeature``
6. Open a Pull Request on the ``develop`` branch, *not* ``main`` (NB: CI checks formatting and linting with `ruff <https://docs.astral.sh/ruff/>`_. Run ``ruff format .`` and ``ruff check .`` locally, or install the pre-commit hooks with ``pre-commit install``, before pushing.)

and we will have a look at your contribution as soon as we can. 

Furthermore, please make sure that your PR passes all automated tests. Review will only happen after that.
Only PRs created on the ``develop`` branch with all tests passing will be considered. The only exception to this rule is if you want to update the documentation in relation to the current release on ``conda`` / ``pip``. 
In that case you may ask to merge directly into ``main``.

Running the tests
-----------------

The tests live in ``tests/`` and are run from inside that directory, as CI does.
They import the installed package, so install *torchquad* in editable mode first (step 2c above).

.. code-block:: bash

   cd tests/
   pytest                                           # the whole suite
   pytest trapezoid_test.py                         # one file
   pytest trapezoid_test.py::test_integrate_torch   # one test

PyTorch is always required, because several test files import it directly.
Most tests for JAX or TensorFlow are skipped if the backend is not installed, and ``pytest -ra`` lists every skip with its reason; ``utils_integration_test.py`` shows a warning instead.
CI installs all four backends and treats any skip as an error (``--error-for-skips``), so install all of them before opening a pull request.

On a GPU machine the backends are imported one after another in the same process, and JAX and TensorFlow reserve most of the GPU memory by default.
If tests fail with out-of-memory errors, set these variables before running ``pytest``:

.. code-block:: bash

   export XLA_PYTHON_CLIENT_PREALLOCATE=false
   export TF_FORCE_GPU_ALLOW_GROWTH=true
   export TF_GPU_ALLOCATOR=cuda_malloc_async

To run the tests on the CPU only, hide the GPUs:

.. code-block:: bash

   CUDA_VISIBLE_DEVICES="" pytest

The formatting, linting and coverage commands that CI runs are listed in :doc:`ci_cd`.
