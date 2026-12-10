# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""
CloudSC with every argument array stored in its physically derived format (``formats.json``),
all arithmetic in fp64 (``storage_only``), against the fp64 program.

Same setup as ``experiment_storage_formats.py --problems cloudsc`` (GPU, no vectorization, the
reference input replicated to ``KLON`` columns): the error of every output is its variance SNR in
dB against fp64, next to the CloudSC time-step noise floor.

Usage::

    python examples/cloudsc_physical_storage/run.py --out <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import dace  # noqa: E402
import experiment_search_cloudsc  # noqa: E402
import experiment_storage_formats as esf  # noqa: E402

from fp_arena.search import ResultStore  # noqa: E402


def main() -> None:
    assert __doc__ is not None
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--formats", type=Path, default=HERE / "formats.json")
    parser.add_argument("--n-samples", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    formats = json.loads(args.formats.read_text())
    pin_map = {name: v["format"] for name, v in formats.items()}

    experiment = experiment_search_cloudsc.build_experiment("cloudsc_physical_storage")
    experiment.storage_only = True
    experiment.gpu_vectorize = False
    arrays = experiment.program.arrays
    sources = {n for n in experiment.inputs if arrays[n].dtype in (dace.float64, dace.float32)}
    if set(pin_map) != sources:
        raise SystemExit(f"formats.json does not match the stored arrays: missing {sorted(sources - set(pin_map))}, "
                         f"unknown {sorted(set(pin_map) - sources)}")
    print(f"== cloudsc: {len(pin_map)} arrays, formats {sorted(set(pin_map.values()))}", flush=True)

    args.store = ResultStore(str(args.out / "cloudsc.db"))
    try:
        rows = esf._accuracy_rows("cloudsc", experiment, [pin_map], args)
    finally:
        args.store.close()
    for r in rows:
        r["format"] = "physical"
    esf._write_csv(args.out / "accuracy.csv", rows)
    esf._print_accuracy(rows)


if __name__ == "__main__":
    main()
