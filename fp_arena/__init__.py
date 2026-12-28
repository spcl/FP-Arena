# Copyright 2024-2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""
FP-Arena: prototype custom floating-point types in DaCe.

Importing the package registers the types into DaCe and makes every SDFG that
uses them compile with the FP-Arena runtime; DaCe itself is not changed.
"""

from fp_arena import flavour as flavour  # raises one ImportError naming the extras when no DaCe is installed

import dace

from fp_arena.blocked import (
    BlockedArrays,
    BlockedCodecError,
    BlockedFormat,
    BlockedStatus,
    ScalePolicy,
    decode,
    encode,
    quantize_with_scale,
    rescale,
)
from fp_arena.blocked_nodes import (
    BlockedDecode,
    BlockedEncode,
    BlockedRescale,
    add_blocked_decode,
    add_blocked_encode,
    add_blocked_rescale,
)
from fp_arena.blocked_symbolic import (
    blocked_decode,
    blocked_encode,
    blocked_encode_status,
    blocked_fit_scale,
    blocked_fit_scale_power_of_two,
)
from fp_arena.blocked_symbolic import register as register_blocked_calls
from fp_arena.dtypes import (
    FP_ARENA_TYPECLASSES,
    STORAGE_FLOAT_PRESETS,
    BlockedFloat,
    Float16sr,
    Float32sr,
    Float64sr,
    StorageFloat,
    StorageOnly,
    Weak,
    blocked_float,
    float16sr,
    float32sr,
    float64sr,
    mpfr,
    register,
    sfloat_e3m4,
    sfloat_e4m3,
    sfloat_e5m2,
    sfloat_e5m10,
    sfloat_e8m7,
    sfloat_e8m10,
    sfloat_e8m23,
    storage_float,
    storage_only,
    weak,
)
from fp_arena.environments import (
    INCLUDE_DIR,
    MPFR,
    FPArenaBlocked,
    FPArenaSR,
    FPArenaStorage,
)
from fp_arena.extensions import (
    attach_environments,
    disable_auto_extensions,
    disable_fast_math,
    enable_auto_extensions,
    enable_fp_arena_extensions,
    needs_precise_math,
    precise_math,
    required_environments,
    uses_fp_arena_types,
)
from fp_arena.half_messages import register as register_half_messages
from fp_arena.storage import StorageFormat
from fp_arena.transformations.blocked_arrays import apply_blocked_storage
from fp_arena.transformations.blocked_storage import (
    BlockedBinding,
    BlockedLoweringError,
    BlockedLoweringResult,
    BlockedRescaleResult,
    BlockedStoreError,
    LoweredBlockedArray,
    RescaleMode,
    check_blocked_status,
    lower_blocked_storage,
    rescale_blocked_array,
)
from fp_arena.transformations.change_and_propagate_fp_types import (
    DEFAULT_PROMOTION_RULES,
    change_and_propagate_fp_types,
)

# Register the types, add SDFG.enable_fp_arena_extensions, and enable SDFGs
# that use the types automatically (undo with disable_auto_extensions()).
register()
register_blocked_calls()
register_half_messages()
dace.SDFG.enable_fp_arena_extensions = enable_fp_arena_extensions
enable_auto_extensions()

__all__ = [
    "DEFAULT_PROMOTION_RULES",
    "BlockedArrays",
    "BlockedBinding",
    "BlockedCodecError",
    "BlockedDecode",
    "BlockedEncode",
    "BlockedFloat",
    "BlockedFormat",
    "BlockedLoweringError",
    "BlockedLoweringResult",
    "BlockedRescale",
    "BlockedRescaleResult",
    "BlockedStatus",
    "BlockedStoreError",
    "LoweredBlockedArray",
    "FP_ARENA_TYPECLASSES",
    "INCLUDE_DIR",
    "MPFR",
    "RescaleMode",
    "ScalePolicy",
    "FPArenaBlocked",
    "FPArenaSR",
    "FPArenaStorage",
    "STORAGE_FLOAT_PRESETS",
    "StorageFloat",
    "StorageFormat",
    "StorageOnly",
    "Weak",
    "Float16sr",
    "Float32sr",
    "Float64sr",
    "add_blocked_decode",
    "add_blocked_encode",
    "add_blocked_rescale",
    "apply_blocked_storage",
    "attach_environments",
    "blocked_decode",
    "blocked_encode",
    "blocked_encode_status",
    "blocked_fit_scale",
    "blocked_fit_scale_power_of_two",
    "blocked_float",
    "change_and_propagate_fp_types",
    "check_blocked_status",
    "decode",
    "disable_auto_extensions",
    "disable_fast_math",
    "enable_auto_extensions",
    "enable_fp_arena_extensions",
    "encode",
    "float16sr",
    "float32sr",
    "float64sr",
    "lower_blocked_storage",
    "mpfr",
    "needs_precise_math",
    "precise_math",
    "quantize_with_scale",
    "register",
    "rescale",
    "rescale_blocked_array",
    "required_environments",
    "sfloat_e3m4",
    "sfloat_e4m3",
    "sfloat_e5m2",
    "sfloat_e5m10",
    "sfloat_e8m7",
    "sfloat_e8m10",
    "sfloat_e8m23",
    "storage_float",
    "uses_fp_arena_types",
    "storage_only",
    "weak",
]
