"""Content-addressed, versioned JSON checkpoints for inference stages."""

import hashlib
import json
import math
import os
import re
import tempfile
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from typing import TypeAlias, cast

CHECKPOINT_VERSION = 1
InputFingerprint: TypeAlias = str


class StageName(StrEnum):
    ASR = "asr"
    ALIGNMENT = "alignment"
    DIARIZATION = "diarization"
    ASSIGNMENT = "assignment"
    EXPORT = "export"


def fingerprint_file(path: Path) -> InputFingerprint:
    """Hash original file bytes without loading the recording into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_value(value: object) -> bool:
    """Accept JSON primitives only; json.dumps alone converts some Python objects."""
    if value is None or isinstance(value, (str, bool, int, float)):
        return True
    if isinstance(value, list):
        return all(_json_value(item) for item in value)
    if isinstance(value, dict):
        return all(
            isinstance(key, str) and _json_value(item) for key, item in value.items()
        )
    return False


def _canonical_json(value: object) -> str:
    if not _json_value(value):
        raise TypeError("checkpoint values must contain JSON primitives only")
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def make_stage_key(
    stage: StageName,
    fingerprint: InputFingerprint,
    effective_config: Mapping[str, object],
    model_ids: Mapping[str, object],
    dependency_versions: Mapping[str, object],
    application_version: str,
    payload_version: str,
) -> str:
    """Hash every effective input supplied for this stage in canonical order.

    The caller supplies stage-specific configuration and model/dependency IDs;
    presentation options should only be supplied to the export stage.
    """
    if not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
        raise ValueError("fingerprint must be a lowercase SHA-256 digest")
    identity = {
        "stage": stage.value,
        "fingerprint": fingerprint,
        "effective_config": dict(effective_config),
        "model_ids": dict(model_ids),
        "dependency_versions": dict(dependency_versions),
        "application_version": application_version,
        "payload_version": payload_version,
    }
    return hashlib.sha256(_canonical_json(identity).encode("utf-8")).hexdigest()


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite JSON number")
    return number


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-JSON numeric constant: {value}")


def _unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


class CheckpointStore:
    """Read and atomically replace private stage artifacts under one cache root."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def path_for(self, stage: StageName, key: str) -> Path:
        if not re.fullmatch(r"[a-z0-9_-]{1,128}", key):
            raise ValueError("checkpoint key must be a safe filename component")
        return self.root / stage.value / f"{key}.json"

    def load_json(self, stage: StageName, key: str) -> dict[str, object] | None:
        """Return a matching complete payload; ignore corrupt or stale artifacts."""
        path = self.path_for(stage, key)
        try:
            if path.is_symlink():
                return None
            with path.open("r", encoding="utf-8") as stream:
                envelope = json.load(
                    stream,
                    parse_constant=_reject_constant,
                    parse_float=_finite_float,
                    object_pairs_hook=_unique_keys,
                )
        except (
            OSError,
            UnicodeError,
            json.JSONDecodeError,
            ValueError,
            RecursionError,
        ):
            return None
        if not isinstance(envelope, dict) or set(envelope) != {
            "checkpoint_version",
            "stage",
            "key",
            "payload",
        }:
            return None
        if (
            type(envelope["checkpoint_version"]) is not int
            or envelope["checkpoint_version"] != CHECKPOINT_VERSION
            or envelope["stage"] != stage.value
            or envelope["key"] != key
            or not isinstance(envelope["payload"], dict)
        ):
            return None
        return cast(dict[str, object], envelope["payload"])

    def save_json(self, stage: StageName, key: str, payload: dict[str, object]) -> Path:
        """Persist one complete JSON envelope by replacing a sibling temp file."""
        path = self.path_for(stage, key)
        if not isinstance(payload, dict):
            raise TypeError("checkpoint payload must be a JSON object")
        content = _canonical_json(
            {
                "checkpoint_version": CHECKPOINT_VERSION,
                "stage": stage.value,
                "key": key,
                "payload": payload,
            }
        ).encode("utf-8")
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, name = tempfile.mkstemp(
            prefix=".checkpoint-", suffix=".tmp", dir=path.parent
        )
        temporary = Path(name)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        return path
