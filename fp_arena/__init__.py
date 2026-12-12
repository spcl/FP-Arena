# Copyright 2024-2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""
FP-Arena: prototype custom floating-point types in DaCe.

Importing the package registers the types into DaCe and makes every SDFG that
uses them compile with the FP-Arena runtime; DaCe itself is not changed.
"""

import dace

from fp_arena.blocked import (
    BlockedArrays,
    BlockedCodecError,
    BlockedFormat,
    decode,
    encode,
    quantize_with_scale,
    rescale,
)
from fp_arena.dtypes import (
    FP_ARENA_TYPECLASSES,
    STORAGE_FLOAT_PRESETS,
    Float16sr,
    Float32sr,
    Float64sr,
    StorageFloat,
    StorageOnly,
    Weak,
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
from fp_arena.storage import StorageFormat
from fp_arena.transformations.blocked_storage import (
    BlockedBinding,
    BlockedLoweringError,
    BlockedLoweringResult,
    BlockedRescaleResult,
    BlockedStoreError,
    LoweredBlockedArray,
    blocked_array_metadata,
    check_blocked_status,
    lower_blocked_storage,
    register_blocked_array,
    remove_blocked_array,
    rename_blocked_array,
    rescale_blocked_array,
    rescale_blocked_map_outputs,
    validate_metadata_record,
)
from fp_arena.transformations.change_and_propagate_fp_types import (
    DEFAULT_PROMOTION_RULES,
    change_and_propagate_fp_types,
)

# Register the types, add SDFG.enable_fp_arena_extensions, and enable SDFGs
# that use the types automatically (undo with disable_auto_extensions()).
register()
dace.SDFG.enable_fp_arena_extensions = enable_fp_arena_extensions
enable_auto_extensions()

__all__ = [
    "DEFAULT_PROMOTION_RULES",
    "BlockedArrays",
    "BlockedBinding",
    "BlockedCodecError",
    "BlockedFormat",
    "BlockedLoweringError",
    "BlockedLoweringResult",
    "BlockedRescaleResult",
    "BlockedStoreError",
    "LoweredBlockedArray",
    "FP_ARENA_TYPECLASSES",
    "INCLUDE_DIR",
    "MPFR",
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
    "attach_environments",
    "blocked_array_metadata",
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
    "register_blocked_array",
    "remove_blocked_array",
    "rename_blocked_array",
    "rescale",
    "rescale_blocked_array",
    "rescale_blocked_map_outputs",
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
    "validate_metadata_record",
    "weak",
]
