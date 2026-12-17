# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""
Derive a storage float format for every CloudSC argument array from its physical range and uncertainty.

For each array ``SPEC`` gives

* ``hi``: the largest magnitude the quantity can take;
* ``floor``: the smallest non-zero magnitude that still matters (below it a value may go to 0 or to
  ``min_normal``). It sits below the code's thresholds (``RLMIN = RAMIN = 1e-8``, ``RICEINIT = 1e-12``;
  rates are multiplied by ``PTSPHY = 3600 s``);
* ``unc``: the uncertainty of the quantity, ``{"rel": r}`` or ``{"abs": u}`` (in its units). For measured
  quantities it is the observation uncertainty; for model-internal ones (tendencies, convective inputs,
  diagnostic fluxes) an estimate of the model uncertainty. Where a range of values is plausible, the
  lower one is used.

The format is the smallest one that holds the range and whose ulp is not above the uncertainty:

* exponent bits ``e``: the fewest with ``max >= hi`` and ``min_normal <= floor``;
* mantissa bits ``m``: the fewest with ``ulp(x) <= unc`` for every ``x`` up to ``hi``: ``2^-m <= r``
  for a relative uncertainty, ``2^(floor(log2 hi) - m) <= u`` for an absolute one.

Every format keeps its sign bit. The script checks each format against ``input.h5`` and
``reference.h5`` (the data maxima must fit) and writes ``formats.json``.

Usage::

    python examples/cloudsc_physical_storage/derive_formats.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from fp_arena.storage import StorageFormat

HERE = Path(__file__).resolve().parent
CLOUDSC = HERE.parents[1] / "fp_arena" / "corpus" / "cloudsc"


def _q(
    meaning: str,
    units: str,
    hi: float,
    floor: float,
    unc: dict[str, float],
    basis: str,
) -> dict[str, Any]:
    return dict(meaning=meaning, units=units, hi=hi, floor=floor, unc=unc, basis=basis)


MODEL = "model-internal; model uncertainty ~50-100%"
_RATE_A = dict(units="1/s", hi=1e-2, floor=1e-13, unc={"rel": 0.5}, basis=MODEL)
_RATE_C = dict(units="kg/kg/s", hi=1e-5, floor=1e-17, unc={"rel": 0.5}, basis=MODEL)
_FLUX = dict(units="kg m-2 s-1", hi=1e-1, floor=1e-12, unc={"rel": 0.1},
             basis="precipitation flux; gauges/radar 10-30%")
_FLUX_MODEL = dict(units="kg m-2 s-1", hi=1e-2, floor=1e-14, unc={"rel": 0.5}, basis=MODEL)

SPEC: dict[str, dict[str, Any]] = {
    # State and forcing.
    "pt": _q("temperature", "K", 350.0, 100.0, {"abs": 0.2}, "radiosonde 0.2-0.5 K"),
    "pq": _q("specific humidity", "kg/kg", 0.04, 1e-9, {"rel": 0.05}, "radiosonde ~5% (lower troposphere)"),
    "pap": _q("full-level pressure", "Pa", 1.1e5, 0.5, {"rel": 1e-4}, "barometer 10 Pa at 1e5 Pa"),
    "paph": _q("half-level pressure", "Pa", 1.1e5, 0.5, {"rel": 1e-4}, "barometer 10 Pa at 1e5 Pa"),
    "pa": _q("cloud fraction", "1", 1.0, 1e-9, {"abs": 0.1}, "observer okta / satellite ~0.1"),
    "pclv": _q("condensate and vapour mixing ratios (liquid, ice, rain, snow, vapour)", "kg/kg",
               0.05, 1e-13, {"rel": 0.05}, "strictest species: vapour as pq (condensate: factor 2)"),
    "pvervel": _q("vertical velocity omega", "Pa/s", 10.0, 1e-5, {"rel": 0.5}, "not observed; ~50-100%"),
    "phrlw": _q("longwave heating rate", "K/s", 1e-3, 1e-9, {"rel": 0.1}, "radiation 10-20%"),
    "phrsw": _q("shortwave heating rate", "K/s", 1e-3, 1e-9, {"rel": 0.1}, "radiation 10-20%"),
    "plsm": _q("land-sea mask", "1", 1.0, 1e-2, {"abs": 0.1}, "fractional mask, ~0.1"),
    # Tendencies from the other schemes.
    "pdyna": dict(meaning="advection tendency of cloud fraction", **_RATE_A),
    "pdynl": dict(meaning="advection tendency of liquid", **_RATE_C),
    "pdyni": dict(meaning="advection tendency of ice", **_RATE_C),
    "pvfa": dict(meaning="vertical-diffusion tendency of cloud fraction", **_RATE_A),
    "pvfl": dict(meaning="vertical-diffusion tendency of liquid", **_RATE_C),
    "pvfi": dict(meaning="vertical-diffusion tendency of ice", **_RATE_C),
    "tendency_tmp_t": _q("incoming tendency of T", "K/s", 1e-2, 1e-9, {"rel": 0.5}, MODEL),
    "tendency_tmp_q": _q("incoming tendency of q", "kg/kg/s", 1e-5, 1e-15, {"rel": 0.5}, MODEL),
    "tendency_tmp_a": dict(meaning="incoming tendency of cloud fraction", **_RATE_A),
    "tendency_tmp_cld": dict(meaning="incoming tendency of the 5 species", **_RATE_C),
    # Convection.
    "pmfu": _q("updraft mass flux", "kg m-2 s-1", 1.0, 1e-8, {"rel": 0.5}, MODEL),
    "pmfd": _q("downdraft mass flux", "kg m-2 s-1", 1.0, 1e-8, {"rel": 0.5}, MODEL),
    "plu": _q("updraft condensate", "kg/kg", 1e-2, 1e-13, {"rel": 0.5}, MODEL),
    "plude": _q("detrained convective liquid", "kg m-3 s-1", 1e-2, 1e-16, {"rel": 0.5}, MODEL),
    "psnde": _q("detrained convective snow", "kg m-3 s-1", 1e-2, 1e-16, {"rel": 0.5}, MODEL),
    "psupsat": _q("supersaturation adjustment", "kg/kg", 1e-3, 1e-13, {"rel": 0.5}, MODEL),
    # Microphysics and aerosol.
    "pccn": _q("cloud condensation nuclei", "m-3", 1e10, 1e5, {"rel": 0.5}, "aerosol climatology ~factor 2"),
    "pnice": _q("ice number concentration", "m-3", 1e8, 1.0, {"rel": 0.5}, "in-situ probes ~factor 2"),
    "plcrit_aer": _q("critical liquid mixing ratio (aerosol)", "kg/kg", 1e-2, 1e-8, {"rel": 0.5}, MODEL),
    "picrit_aer": _q("critical ice mixing ratio (aerosol)", "kg/kg", 1e-2, 1e-8, {"rel": 0.5}, MODEL),
    "pre_ice": _q("ice effective radius", "um", 200.0, 1.0, {"rel": 0.2}, "retrievals ~20%"),
    # Outputs and accumulators.
    "tendency_loc_t": _q("cloud-scheme tendency of T", "K/s", 1e-2, 1e-9, {"rel": 0.5}, MODEL),
    "tendency_loc_q": _q("cloud-scheme tendency of q", "kg/kg/s", 1e-5, 1e-15, {"rel": 0.5}, MODEL),
    "tendency_loc_a": dict(meaning="cloud-scheme tendency of cloud fraction", **_RATE_A),
    "tendency_loc_cld": dict(meaning="cloud-scheme tendency of the 5 species", **_RATE_C),
    "pcovptot": _q("precipitation fraction", "1", 1.0, 1e-6, {"abs": 0.1}, "radar ~0.1"),
    "prainfrac_toprfz": _q("rain fraction at top of refreezing layer", "1", 1.0, 1e-6, {"abs": 0.1}, "~0.1"),
    "pfplsl": dict(meaning="rain precipitation flux", **_FLUX),
    "pfplsn": dict(meaning="snow precipitation flux", **_FLUX),
    "pfsqlf": dict(meaning="liquid flux", **_FLUX),
    "pfsqif": dict(meaning="ice flux", **_FLUX),
    "pfsqrf": dict(meaning="rain flux", **_FLUX),
    "pfsqsf": dict(meaning="snow flux", **_FLUX),
    "pfhpsl": _q("enthalpy flux of rain", "J m-2 s-1", 3e5, 1e-6, {"rel": 0.1}, "flux x latent heat; 10-30%"),
    "pfhpsn": _q("enthalpy flux of snow", "J m-2 s-1", 3e5, 1e-6, {"rel": 0.1}, "flux x latent heat; 10-30%"),
    "pfsqltur": dict(meaning="turbulent liquid flux", **_FLUX_MODEL),
    "pfsqitur": dict(meaning="turbulent ice flux", **_FLUX_MODEL),
    "pfcqlng": dict(meaning="negative-fixer liquid flux", **_FLUX_MODEL),
    "pfcqnng": dict(meaning="negative-fixer ice flux", **_FLUX_MODEL),
    "pfcqrng": dict(meaning="negative-fixer rain flux", **_FLUX_MODEL),
    "pfcqsng": dict(meaning="negative-fixer snow flux", **_FLUX_MODEL),
}


def exponent_bits(hi: float, floor: float) -> int:
    for e in range(1, 11):
        f = StorageFormat(e, 52)
        if f.max >= hi and f.min_normal <= floor:
            return e
    raise ValueError(f"no exponent size holds [{floor}, {hi}]")


def mantissa_bits(hi: float, unc: dict[str, float]) -> int:
    if "rel" in unc:
        return max(0, math.ceil(-math.log2(unc["rel"])))
    return max(0, math.ceil(math.floor(math.log2(hi)) - math.log2(unc["abs"])))


def _data(path: Path) -> dict[str, np.ndarray]:
    with h5py.File(path) as f:
        return {k.lower(): np.asarray(f[k], dtype=float) for k in f if f[k].dtype.kind == "f" and f[k].size > 1}


def main() -> None:
    data = {"input": _data(CLOUDSC / "input.h5"), "reference": _data(CLOUDSC / "reference.h5")}
    out = {}
    bad = []
    for name, s in SPEC.items():
        e, m = exponent_bits(s["hi"], s["floor"]), mantissa_bits(s["hi"], s["unc"])
        fmt = StorageFormat(e, m)
        entry = dict(s, format=fmt.key, bits=fmt.total_bits, max=fmt.max, min_normal=fmt.min_normal,
                     ulp_rel=fmt.eps)
        for which, d in data.items():
            if name in d:
                a = np.abs(d[name])
                nz = a[a != 0]
                entry[f"{which}_max_abs"] = float(a.max())
                entry[f"{which}_below_min_normal"] = float((nz < fmt.min_normal).sum() / a.size)
                if a.max() > fmt.max:
                    bad.append(f"{name}: {which} max {a.max():.3g} > format max {fmt.max:.3g}")
        out[name] = entry
    if bad:
        raise SystemExit("formats do not hold the data:\n" + "\n".join(bad))
    (HERE / "formats.json").write_text(json.dumps(out, indent=2) + "\n")
    bits = sum(int(v["bits"]) for v in out.values())
    print(f"{'array':18} {'format':8} {'bits':>4}  {'below min_normal (input / ref)':>30}")
    for name, v in out.items():
        below = " / ".join(f"{100 * v[k]:.2f}%" for k in ("input_below_min_normal", "reference_below_min_normal")
                           if k in v)
        print(f"{name:18} {v['format']:8} {v['bits']:4}  {below:>30}")
    print(f"mean bits per value: {bits / len(out):.1f} (unweighted over {len(out)} arrays)")


if __name__ == "__main__":
    main()
