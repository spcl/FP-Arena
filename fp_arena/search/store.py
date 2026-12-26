# Copyright 2019-2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""
Append-only results database.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from dataclasses import asdict
from datetime import datetime, timezone
from enum import Enum
from typing import TYPE_CHECKING, Any

import numpy as np
from pydantic import BaseModel, ConfigDict, TypeAdapter

if TYPE_CHECKING:
    from dace.transformation.passes.vectorization.config import VectorizeConfig

from fp_arena.search.config import PrecisionMap
from fp_arena.search.results import (
    ErrorResult,
    PerfResult,
    PerturbationResult,
    SearchEvaluation,
    SearchResult,
)

DEFAULT_DB_PATH = ".fp_arena_results.db"

StoredPayload = (
    PerfResult | ErrorResult | PerturbationResult | SearchResult | SearchEvaluation
)

#: The result type stored under each ``kind`` column value.
RESULT_OF: dict[str, type[StoredPayload]] = {
    "performance": PerfResult,
    "error": ErrorResult,
    "perturbation": PerturbationResult,
    "search": SearchResult,
    "search_evaluation": SearchEvaluation,
}
_KIND_OF = {result: kind for kind, result in RESULT_OF.items()}

#: Non-finite floats are written as the JSON constants ``-Infinity`` / ``NaN``.
JSON_CONFIG = ConfigDict(ser_json_inf_nan="constants")
PRECISION_JSON = TypeAdapter(PrecisionMap, config=JSON_CONFIG)
SYMBOLS_JSON = TypeAdapter(dict[str, int | float], config=JSON_CONFIG)
SCALARS_JSON = TypeAdapter(dict[str, int | float | bool | str], config=JSON_CONFIG)
VECTORIZATION_JSON = TypeAdapter(dict[str, Any] | None, config=JSON_CONFIG)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS results (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    kind          TEXT NOT NULL,        -- 'performance' | 'error' | 'perturbation' | 'search' | 'search_evaluation'
    experiment    TEXT NOT NULL,        -- ExperimentConfig.name
    created_at    TEXT NOT NULL,        -- ISO-8601 UTC
    precision     TEXT NOT NULL,        -- JSON: the precision map
    symbols       TEXT NOT NULL,        -- JSON: the SDFG free-symbol values
    scalars       TEXT NOT NULL,        -- JSON: the non-array scalar arguments
    vectorization TEXT NOT NULL,        -- JSON: the applied VectorizeConfig, null if unvectorized
    payload       TEXT NOT NULL         -- JSON: the full result record
);
CREATE INDEX IF NOT EXISTS idx_results_lookup ON results (experiment, kind);
"""


def _jsonable(value: Any) -> Any:
    """An enum knob as its string form (its value for the string enums, else its name)."""
    if isinstance(value, Enum):
        return value.value if isinstance(value.value, str) else value.name
    return value


def vectorization_fields(config: VectorizeConfig | None) -> dict[str, Any] | None:
    """The applied vectorization config as JSON fields; ``None`` (no vectorization) stays ``None``."""
    if config is None:
        return None
    return {k: _jsonable(v) for k, v in asdict(config).items()}


class StoredResult(BaseModel):
    """One row from the database."""

    model_config = ConfigDict(extra="forbid")

    id: int
    kind: str
    experiment: str
    created_at: str
    precision: PrecisionMap
    symbols: dict[str, int | float]
    scalars: dict[str, int | float | bool | str]
    payload: StoredPayload
    vectorization: dict[str, Any] | None = None


def plain_values(values: Mapping[str, Any] | None) -> dict[str, Any]:
    """``values`` with NumPy scalars, which a run takes too, as the Python scalars of the record."""
    return {name: v.item() if isinstance(v, np.generic) else v for name, v in (values or {}).items()}


class ResultStore:
    """A thin SQLite wrapper for appending and querying experiment results."""

    def __init__(self, path: str = DEFAULT_DB_PATH):
        self.path = path
        self._con = sqlite3.connect(path, check_same_thread=False)
        self._con.row_factory = sqlite3.Row
        self._con.execute("PRAGMA busy_timeout=30000")
        self._con.executescript(_SCHEMA)
        self._con.commit()

    def close(self) -> None:
        self._con.close()

    def add(
        self,
        experiment: str,
        result: PerfResult
        | ErrorResult
        | PerturbationResult
        | SearchResult
        | SearchEvaluation,
        symbols: Mapping[str, int | float] | None = None,
        scalars: Mapping[str, int | float | bool | str] | None = None,
        vectorization: VectorizeConfig | None = None,
    ) -> int:
        """Append one result record. :returns: the new row id."""
        kind = _KIND_OF.get(type(result))
        if kind is None:
            raise TypeError(f"Cannot store a {type(result).__name__}")
        with self._con:
            cur = self._con.execute(
                "INSERT INTO results (kind, experiment, created_at, precision, symbols, scalars, vectorization, payload) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    kind,
                    experiment,
                    datetime.now(timezone.utc).isoformat(),
                    PRECISION_JSON.dump_json(result.precision).decode(),
                    SYMBOLS_JSON.dump_json(plain_values(symbols)).decode(),
                    SCALARS_JSON.dump_json(plain_values(scalars)).decode(),
                    VECTORIZATION_JSON.dump_json(vectorization_fields(vectorization)).decode(),
                    result.model_dump_json(),
                ),
            )
            if cur.lastrowid is None:
                raise RuntimeError("INSERT returned no row id")
            return cur.lastrowid

    def query(
        self, experiment: str | None = None, kind: str | None = None
    ) -> list[StoredResult]:
        """Fetch stored results, newest first, optionally filtered by experiment/kind."""
        clauses, params = [], []
        if experiment is not None:
            clauses.append("experiment = ?")
            params.append(experiment)
        if kind is not None:
            clauses.append("kind = ?")
            params.append(kind)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = self._con.execute(
            f"SELECT * FROM results{where} ORDER BY id DESC", params
        ).fetchall()
        return [
            StoredResult(
                id=r["id"],
                kind=r["kind"],
                experiment=r["experiment"],
                created_at=r["created_at"],
                precision=PRECISION_JSON.validate_json(r["precision"]),
                symbols=SYMBOLS_JSON.validate_json(r["symbols"]),
                scalars=SCALARS_JSON.validate_json(r["scalars"]),
                payload=RESULT_OF[r["kind"]].model_validate_json(r["payload"]),
                vectorization=VECTORIZATION_JSON.validate_json(r["vectorization"]),
            )
            for r in rows
        ]
