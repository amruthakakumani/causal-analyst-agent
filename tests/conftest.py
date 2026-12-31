"""One thread per process, set before any test loads numpy.

Some tests start one process per core. If each also uses every core, the suite
takes minutes instead of seconds.
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
