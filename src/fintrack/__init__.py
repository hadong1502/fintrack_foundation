"""fintrack: desktop app for larval zebrafish pose estimation and fine-tuning.

Importing the package caps the BLAS/OpenMP thread pools at 2 threads (required on the lab laptops). This must
happen before numpy is first imported, so this module sets the variables and imports nothing heavy itself.
A value already set in the environment is kept.
"""

from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_var, "2")
del _var

__version__ = "0.1.0"
