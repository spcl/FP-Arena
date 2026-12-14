# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""
The blocked codec as calls a tasklet or a symbolic expression can spell.

``blocked_decode(v, s)``, ``blocked_encode(x, s)``, ``blocked_encode_status(x, s)``,
``blocked_fit_scale(m)`` and ``blocked_fit_scale_power_of_two(m)`` are sympy Functions, like
DaCe's ``int_floor``. In a Python tasklet they lower to the ``fp_arena::blocked::`` call of the
C++ runtime; in a symbolic expression (memlet, interstate edge) DaCe parses them to these
classes and its C++ printer prints the same call. :func:`register` installs both hooks.

The calls are scalar: ``blocked_decode`` computes in double, ``blocked_encode`` and its status
compute in the value's type, and ``blocked_fit_scale*`` returns a scale of the maximum's type
(NaN when no positive finite scale fits, so a later encode reports ``invalid_scale``).
"""

from __future__ import annotations

from typing import Any, ClassVar

import sympy
from dace import symbolic
from dace.codegen import cppunparse


class BlockedCall(sympy.Function):
    """A blocked codec call: prints as itself in Python and as ``cpp_name`` in C++."""

    cpp_name: ClassVar[str] = ""

    def _sympystr(self, printer: Any) -> str:
        arguments = ", ".join(printer._print(argument) for argument in self.args)
        name = self.cpp_name if isinstance(printer, symbolic.CppPrinter) else type(self).__name__
        return f"{name}({arguments})"


class blocked_decode(BlockedCall):  # Lower case like DaCe's int_floor: the name is the spelling in code
    """``blocked_decode(payload, scale)``: the native value, ``payload * scale`` in double."""

    nargs = 2
    cpp_name = "fp_arena::blocked::decode"


class blocked_encode(BlockedCall):
    """``blocked_encode(value, scale)``: the int8 payload, 0 where the status is nonzero."""

    nargs = 2
    cpp_name = "fp_arena::blocked::encode_value"


class blocked_encode_status(BlockedCall):
    """``blocked_encode_status(value, scale)``: the int32 status of that encode (0 is ok)."""

    nargs = 2
    cpp_name = "fp_arena::blocked::encode_status"


class blocked_fit_scale(BlockedCall):
    """``blocked_fit_scale(maximum)``: the linear-policy scale of a tile with this maximum magnitude."""

    nargs = 1
    cpp_name = "fp_arena::blocked::fit_scale_linear"


class blocked_fit_scale_power_of_two(BlockedCall):
    """``blocked_fit_scale_power_of_two(maximum)``: the power-of-two-policy scale of that tile."""

    nargs = 1
    cpp_name = "fp_arena::blocked::fit_scale_power_of_two"


BLOCKED_CALLS: dict[str, type[BlockedCall]] = {
    call.__name__: call
    for call in (blocked_decode, blocked_encode, blocked_encode_status, blocked_fit_scale, blocked_fit_scale_power_of_two)
}


def renamed_calls() -> dict[str, str]:
    """The table of calls the C++ unparser emits under another name: ``renamed_calls`` in spcl's dace (2.0 and main),
    ``_renamed_funcs`` in DaCe extended. Each line has exactly one of the two."""
    unparser = vars(cppunparse.CPPUnparser)
    table: dict[str, str] = unparser["renamed_calls"] if "renamed_calls" in unparser else unparser["_renamed_funcs"]
    return table


def register() -> None:
    """Make DaCe parse the calls in symbolic strings and lower them in tasklets; idempotent."""
    symbolic._PYSTR2SYM_locals.update(BLOCKED_CALLS)
    symbolic._pystr_to_symbolic_cached.cache_clear()
    renamed_calls().update({name: call.cpp_name for name, call in BLOCKED_CALLS.items()})
