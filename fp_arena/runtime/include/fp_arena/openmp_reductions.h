// Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
//
// OpenMP knows no reduction of a class type, so every value type declares its own. Use the macro in the namespace
// of the type: a reduction clause finds the declaration there from any scope.
#pragma once

#include <cmath>

#if defined(_OPENMP)
#define FP_ARENA_PRAGMA(...) _Pragma(#__VA_ARGS__)
#define FP_ARENA_OPENMP_REDUCTIONS(T)                                                                                 \
    FP_ARENA_PRAGMA(omp declare reduction(+ : T : omp_out += omp_in) initializer(omp_priv = T(0)))                    \
    FP_ARENA_PRAGMA(omp declare reduction(* : T : omp_out *= omp_in) initializer(omp_priv = T(1)))                    \
    FP_ARENA_PRAGMA(omp declare reduction(min : T : omp_out = omp_in < omp_out ? omp_in : omp_out)                    \
                        initializer(omp_priv = T(HUGE_VAL)))                                                          \
    FP_ARENA_PRAGMA(omp declare reduction(max : T : omp_out = omp_out < omp_in ? omp_in : omp_out)                    \
                        initializer(omp_priv = T(-HUGE_VAL)))
#else
#define FP_ARENA_OPENMP_REDUCTIONS(T)
#endif
