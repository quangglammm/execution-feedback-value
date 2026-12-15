"""Keep BLAS single-threaded: our matrices are tiny, and many threads on a busy machine
make the analysis tests 10x slower. Must run before numpy is imported."""

import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")
