"""Experiment configuration: a small, validated, YAML-backed schema.

Design notes
------------
* The schema is intentionally thin. ``name``/``method``/``seed`` are typed and
  validated because every experiment needs them; everything method-specific
  lives in the free-form ``params`` mapping, which each compression module will
  document when it is implemented.
* ``name`` and ``method`` are restricted to a slug pattern because they are
  later used to build artifact filenames. Rejecting ``../`` and friends here
  prevents path traversal bugs before they can happen.
* Unknown top-level keys are rejected rather than ignored. A typo such as
  ``sparsiy: 0.5`` should fail loudly instead of silently running with the
  default value.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import yaml

SCHEMA_VERSION = 1

#: Allowed characters for ``name`` and ``method``. Must start alphanumerically.
SLUG_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]*$"
_SLUG_RE = re.compile(SLUG_PATTERN)

_KNOWN_KEYS = frozenset(
    {"schema_version", "name", "method", "seed", "params", "description", "created_at"}
)
_REQUIRED_KEYS = ("name", "method")


class ConfigError(ValueError):
    """Raised when a configuration is missing, malformed, or invalid."""


def _utc_now() -> str:
    """Current UTC time as an ISO-8601 string (second resolution)."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _validate_slug(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"'{field_name}' must be a non-empty string, got {value!r}")
    if not _SLUG_RE.match(value):
        raise ConfigError(
            f"'{field_name}' must match {SLUG_PATTERN} "
            f"(letters, digits, '.', '_', '-'; must start with a letter or digit), "
            f"got {value!r}"
        )
    return value


def _validate_int(value: Any, field_name: str, *, minimum: int | None = None) -> int:
    # bool is a subclass of int, so reject it explicitly.
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"'{field_name}' must be an integer, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ConfigError(f"'{field_name}' must be >= {minimum}, got {value}")
    return value


@dataclass
class ExperimentConfig:
    """A single reproducible experiment definition.

    Attributes:
        name: Short slug identifying the experiment (also used in filenames).
        method: Compression method slug, e.g. ``baseline``, ``quantization``.
        seed: Non-negative random seed recorded with the run.
        params: Method-specific settings; free-form but must be a mapping.
        description: Human-readable notes about the experiment.
        schema_version: Version of this schema the file was written with.
        created_at: UTC ISO-8601 timestamp, filled in automatically.
    """

    name: str
    method: str
    seed: int = 42
    params: dict[str, Any] = field(default_factory=dict)
    description: str = ""
    schema_version: int = SCHEMA_VERSION
    created_at: str = field(default_factory=_utc_now)

    def __post_init__(self) -> None:
        _validate_slug(self.name, "name")
        _validate_slug(self.method, "method")
        _validate_int(self.seed, "seed", minimum=0)
        _validate_int(self.schema_version, "schema_version", minimum=1)
        if self.schema_version > SCHEMA_VERSION:
            raise ConfigError(
                f"configuration schema_version {self.schema_version} is newer than the "
                f"supported version {SCHEMA_VERSION}; upgrade nncompress to read it"
            )
        if not isinstance(self.params, dict):
            raise ConfigError(
                f"'params' must be a mapping, got {type(self.params).__name__}"
            )
        if not isinstance(self.description, str):
            raise ConfigError(
                f"'description' must be a string, got {type(self.description).__name__}"
            )
        if not isinstance(self.created_at, str) or not self.created_at:
            raise ConfigError("'created_at' must be a non-empty string")

    def to_dict(self) -> dict[str, Any]:
        """Return a plain, YAML-serialisable dictionary (stable key order)."""
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "method": self.method,
            "seed": self.seed,
            "description": self.description,
            "created_at": self.created_at,
            "params": self.params,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ExperimentConfig":
        """Build a config from a mapping, validating keys and types."""
        if not isinstance(data, Mapping):
            raise ConfigError(
                f"configuration must be a mapping, got {type(data).__name__}"
            )

        unknown = sorted(set(data) - _KNOWN_KEYS)
        if unknown:
            raise ConfigError(
                f"unknown configuration key(s): {', '.join(unknown)}. "
                f"Known keys: {', '.join(sorted(_KNOWN_KEYS))}"
            )

        missing = [key for key in _REQUIRED_KEYS if key not in data]
        if missing:
            raise ConfigError(
                f"missing required configuration key(s): {', '.join(missing)}"
            )

        payload = dict(data)
        # YAML renders an empty block as None; treat that as "not provided".
        if payload.get("params") is None:
            payload["params"] = {}
        if payload.get("description") is None:
            payload["description"] = ""

        return cls(**payload)

    def save(self, path: str | Path) -> Path:
        """Write the configuration to ``path`` as YAML, creating parent dirs."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(
                self.to_dict(),
                handle,
                sort_keys=False,
                default_flow_style=False,
                allow_unicode=True,
            )
        return destination

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentConfig":
        """Read and validate a YAML configuration file."""
        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(f"configuration file not found: {source}")

        try:
            raw = yaml.safe_load(source.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise ConfigError(f"invalid YAML in {source}: {exc}") from exc

        if raw is None:
            raise ConfigError(f"configuration file is empty: {source}")

        return cls.from_dict(raw)
