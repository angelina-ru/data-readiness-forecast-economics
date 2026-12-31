"""Run the whole chain on synthetic data, from the raw sources to the manuscript tables.

Structure only: the data are invented and no number written here means anything. The run
exists so that a change to the code can be checked against an earlier run of the same
chain (`tools/compare_to_reference.py`), without access to the confidential data.

The code under test is copied into WORKDIR/repo and run there, so its outputs never touch
the working tree. The run profile "smoke" (`readiness.config`) makes the search and the
ensembles small.

Results end up in WORKDIR/results: `outputs/` and `data/` (the intermediate files below
DATA_ROOT).

Usage:  python tests/run_chain.py WORKDIR
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def remove_folder(folder: Path, attempts: int = 10) -> None:
    """Delete a folder of an earlier run. A folder on Windows that is synchronised can be
    write-protected, or held for a moment by the synchronisation, so what cannot be deleted is
    made writable and tried again."""
    def writable_and_again(function, path, error):
        if isinstance(error, FileNotFoundError):
            return
        if function not in (os.rmdir, os.unlink, os.remove):
            raise error
        os.chmod(path, stat.S_IRWXU)
        function(path)

    for attempt in range(1, attempts + 1):
        try:
            if folder.exists():
                shutil.rmtree(folder, onexc=writable_and_again)
            return
        except OSError as error:
            if attempt == attempts:
                raise SystemExit(f"{folder} cannot be deleted ({error}). Pause the "
                                 f"synchronisation or close programs that use it, delete the "
                                 f"folder by hand and start again.")
            time.sleep(1)


def run(command: list[str], cwd: Path, env: dict, logfile: Path) -> None:
    log(" ".join(Path(c).name if c.endswith(".py") else c for c in command[1:]))
    started = time.perf_counter()
    with logfile.open("a", encoding="utf-8") as out:
        out.write(f"\n$ {' '.join(command)}\n")
        out.flush()
        result = subprocess.run(command, cwd=cwd, env=env, stdout=out,
                                stderr=subprocess.STDOUT)
    if result.returncode != 0:
        raise SystemExit(f"failed after {time.perf_counter() - started:.0f} s, "
                         f"see {logfile}")
    log(f"    {time.perf_counter() - started:.0f} s")


def run_chain(work: Path, sources: Path | None = None) -> Path:
    """Run the chain in `work`, on the sources in the given folder or, without one, on newly
    written synthetic data. Returns the folder with the results."""
    remove_folder(work)
    code, data = work / "repo", work / "Data"
    for part in ("src", "scripts"):
        shutil.copytree(REPO / part, code / part,
                        ignore=shutil.ignore_patterns("__pycache__", "Data"))
    logfile = work / "run.log"
    python = sys.executable

    # One thread for every library: results of the boosting libraries and of TensorFlow
    # depend on the number of threads, and with one they are the same on any machine.
    env = {**os.environ, "DATA_ROOT": str(data), "MPLBACKEND": "Agg",
           "SOURCE_DATE_EPOCH": "0", "PYTHONHASHSEED": "0", "TF_DETERMINISTIC_OPS": "1",
           "LOKY_MAX_CPU_COUNT": "1", "OMP_NUM_THREADS": "1", "TF_NUM_INTRAOP_THREADS": "1",
           "TF_NUM_INTEROP_THREADS": "1", "TF_CPP_MIN_LOG_LEVEL": "3",
           "PYTHONWARNINGS": "ignore", "RUN_PROFILE": "smoke",
           "PYTHONPATH": str(code / "src")}

    def script(name: str, *args: str) -> None:
        run([python, str(code / "scripts" / name), *args], code, env, logfile)

    started = time.perf_counter()
    if sources is None:
        run([python, str(REPO / "tests" / "synthetic_data.py"), str(data)], work, env,
            logfile)
    else:
        shutil.copytree(sources, data / "00_Sources")

    script("run_all.py", "--fit")

    results = work / "results"
    shutil.copytree(code / "outputs", results / "outputs")
    for part in ("00_Sources", "01_Raw", "02_Cleaned", "03_Encoded", "04_Fits"):
        shutil.copytree(data / part, results / "data" / part)
    shutil.copy2(data / "MMMA_prices.csv", results / "data" / "MMMA_prices.csv")

    log(f"chain finished in {(time.perf_counter() - started) / 60:.1f} min; "
        f"results in {results}")
    return results


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    run_chain(Path(sys.argv[1]).resolve())


if __name__ == "__main__":
    main()
