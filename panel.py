import io
from pathlib import Path
import subprocess

import polars as pl

HERE = Path(__file__).resolve().parent


def engine(mode, text, *args):
    program = next(p for b in ("build", "build-linux") for p in (HERE / b / "engine.exe", HERE / b / "engine") if p.exists())
    done = subprocess.run([program, mode, *map(str, args)], input=text, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(done.stderr.strip())
    return pl.read_csv(io.StringIO(done.stdout), infer_schema_length=None)
