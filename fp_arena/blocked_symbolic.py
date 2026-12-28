# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""
C++ runtime calls that tasklets and symbolic expressions can use: the blocked codec and ``round_to_half``.

The calls are sympy Functions, like DaCe's ``int_floor``. A Python tasklet and a symbolic expression both become
the same C++ call. :func:`register` installs both hooks.

All calls are scalar. ``blocked_decode`` computes in double. ``blocked_encode`` and its status compute in the
value's type. ``blocked_fit_scale*`` returns a scale of the maximum's type. It returns NaN when no positive
finite scale fits, so a later encode reports ``invalid_scale``.
"""

from __future__ import annotations

from typing import Any, ClassVar

import sympy
from dace import symbolic
from dace.codegen import cppunparse

from fp_arena import flavour

#: The class of DaCe's printers. In DaCe extended ``DaceSympyPrinter`` only picks one and is not their base.
DACE_PRINTER = symbolic.DacePrinter if flavour.EXTENDED else symbolic.DaceSympyPrinter


class RuntimeCall(sympy.Function):
    """Prints as itself in Python and as ``cpp_name`` in C++."""

    cpp_name: ClassVar[str] = ""

    def _sympystr(self, printer: Any) -> str:
        arguments = ", ".join(printer._print(argument) for argument in self.args)
        cpp = isinstance(printer, DACE_PRINTER) and printer.cpp_mode
        name = self.cpp_name if cpp else type(self).__name__
        return f"{name}({arguments})"


class blocked_decode(RuntimeCall):  # Lower case like DaCe's int_floor: the name is the spelling in code
    """``blocked_decode(payload, scale)``: the native value, ``payload * scale`` in double."""

    nargs = 2
    cpp_name = "fp_arena::blocked::decode"


class blocked_encode(RuntimeCall):
    """``blocked_encode(value, scale)``: the int8 payload, 0 where the status is nonzero."""

    nargs = 2
    cpp_name = "fp_arena::blocked::encode_value"


class blocked_encode_status(RuntimeCall):
    """``blocked_encode_status(value, scale)``: the int32 status of that encode (0 is ok)."""

    nargs = 2
    cpp_name = "fp_arena::blocked::encode_status"


class blocked_fit_scale(RuntimeCall):
    """``blocked_fit_scale(maximum)``: the linear-policy scale of a tile with this maximum magnitude."""

    nargs = 1
    cpp_name = "fp_arena::blocked::fit_scale_linear"


class blocked_fit_scale_power_of_two(RuntimeCall):
    """``blocked_fit_scale_power_of_two(maximum)``: the power-of-two-policy scale of that tile."""

    nargs = 1
    cpp_name = "fp_arena::blocked::fit_scale_power_of_two"


BLOCKED_CALLS: dict[str, type[RuntimeCall]] = {
    call.__name__: call
    for call in (blocked_decode, blocked_encode, blocked_encode_status, blocked_fit_scale, blocked_fit_scale_power_of_two)
}


class round_to_half(RuntimeCall):
    """``round_to_half(value)``: a double rounded to binary16 once, as a float. Needs ``FPArenaSR``."""

    nargs = 1
    cpp_name = "fp_arena::round_to_half"


def register() -> None:
    """Make DaCe parse the calls and lower them in tasklets. Safe to call twice."""
    calls: dict[str, type[RuntimeCall]] = {**BLOCKED_CALLS, round_to_half.__name__: round_to_half}
    symbolic._PYSTR2SYM_locals.update(calls)
    symbolic._pystr_to_symbolic_cached.cache_clear()
    cppunparse.CPPUnparser.renamed_calls.update({name: call.cpp_name for name, call in calls.items()})
    # spcl's dace names the casts to its other native types only
    for casts in (symbolic.TYPECAST_CPP, cppunparse.CPPUnparser.renamed_calls):
        casts.setdefault("float16", "dace::float16")
