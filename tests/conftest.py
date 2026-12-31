"""The package needs a data folder when it is imported; the tests get an empty one. One
thread per library keeps the small fits fast and their results repeatable."""

import os
import tempfile

os.environ["DATA_ROOT"] = tempfile.mkdtemp(prefix="readiness_tests_")
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["LOKY_MAX_CPU_COUNT"] = "1"
