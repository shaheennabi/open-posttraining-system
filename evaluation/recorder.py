"""Atomic JSON trajectory persistence independent of episode execution."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from collections.abc import Mapping
from zipfile import ZIP_DEFLATED, ZipFile

from evaluation.trajectory import EpisodeRecord


class TrajectorySerializationError(ValueError):
    """The record could not be encoded as the documented JSON schema."""


class TrajectoryStorageError(OSError):
    """A serialized trajectory could not be persisted or read."""


class TrajectoryRecorder:
    """Store one versioned JSON document per episode in a caller-selected directory."""

    def __init__(self, output_dir: str | Path) -> None:
        if not str(output_dir).strip():
            raise ValueError("output_dir must be a non-empty path")
        self.output_dir = Path(output_dir)

    def record_episode(self, record: EpisodeRecord) -> Path:
        if not isinstance(record, EpisodeRecord):
            raise TypeError("record must be an EpisodeRecord")
        try:
            payload = json.dumps(
                record.to_dict(),
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
                indent=2,
            ).encode("utf-8") + b"\n"
        except (TypeError, ValueError) as exc:
            raise TrajectorySerializationError(f"could not serialize episode {record.episode_id!r}: {exc}") from exc

        destination = self.output_dir / f"{record.record_id}.json"
        temporary_path: Path | None = None
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            descriptor, temporary = tempfile.mkstemp(prefix=".episode-", suffix=".tmp", dir=self.output_dir)
            temporary_path = Path(temporary)
            with os.fdopen(descriptor, "wb") as output:
                output.write(payload)
                output.flush()
                os.fsync(output.fileno())
            # A hard link publishes the complete file and fails atomically on duplicate IDs.
            os.link(temporary_path, destination)
            return destination
        except FileExistsError as exc:
            raise FileExistsError(f"episode {record.episode_id!r} is already recorded") from exc
        except OSError as exc:
            raise TrajectoryStorageError(f"could not persist episode {record.episode_id!r}: {exc}") from exc
        finally:
            if temporary_path is not None:
                try:
                    temporary_path.unlink(missing_ok=True)
                except OSError:
                    pass

    def record_run_artifact(self, record: EpisodeRecord, entries: Mapping[str, bytes | str]) -> Path:
        """Write the episode and supplied run evidence into one self-contained ZIP."""
        if not isinstance(record, EpisodeRecord):
            raise TypeError("record must be an EpisodeRecord")
        if not isinstance(entries, Mapping):
            raise TypeError("entries must be a mapping of relative paths to bytes or text")
        path = self.output_dir / f"eval_artifacts_{record.episode_id}.zip"
        payloads: dict[str, bytes] = {
            "episodes/trajectory.json": json.dumps(
                record.to_dict(), ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2,
            ).encode("utf-8") + b"\n"
        }
        for name, value in entries.items():
            entry_path = Path(name) if isinstance(name, str) else Path(".")
            if (not isinstance(name, str) or not name.strip() or entry_path.is_absolute()
                    or entry_path.drive or name.startswith(("/", "\\")) or "\\" in name
                    or ".." in entry_path.parts or name in payloads):
                raise ValueError("artifact entries require unique safe relative paths")
            if not isinstance(value, (bytes, str)):
                raise TypeError("artifact entry values must be bytes or strings")
            payloads[name] = value.encode("utf-8") if isinstance(value, str) else value

        temporary_path: Path | None = None
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            descriptor, temporary = tempfile.mkstemp(prefix=".eval-artifact-", suffix=".tmp", dir=self.output_dir)
            temporary_path = Path(temporary)
            with os.fdopen(descriptor, "wb") as output:
                with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
                    for name, value in payloads.items():
                        archive.writestr(name, value)
                output.flush()
                os.fsync(output.fileno())
            os.link(temporary_path, path)
            return path
        except FileExistsError as exc:
            raise FileExistsError(f"run {record.episode_id!r} already has an artifact") from exc
        except OSError as exc:
            raise TrajectoryStorageError(f"could not persist run artifact for {record.episode_id!r}: {exc}") from exc
        finally:
            if temporary_path is not None:
                try:
                    temporary_path.unlink(missing_ok=True)
                except OSError:
                    pass

    def load_episode(self, episode_id: str) -> EpisodeRecord:
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ValueError("episode_id must be a non-empty string")
        record_id = _record_id(episode_id)
        path = self.output_dir / f"{record_id}.json"
        try:
            with path.open("r", encoding="utf-8") as source:
                data = json.load(source)
            record = EpisodeRecord.from_dict(data)
        except FileNotFoundError:
            raise
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            raise TrajectoryStorageError(f"could not load episode {episode_id!r}: {exc}") from exc
        if record.episode_id != episode_id:
            raise TrajectoryStorageError("record identifier does not match its stored episode ID")
        return record

    def list_episodes(self) -> tuple[EpisodeRecord, ...]:
        if not self.output_dir.exists():
            return ()
        records = []
        for path in sorted(self.output_dir.glob("episode-*.json")):
            try:
                with path.open("r", encoding="utf-8") as source:
                    records.append(EpisodeRecord.from_dict(json.load(source)))
            except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
                raise TrajectoryStorageError(f"could not load trajectory file {path}: {exc}") from exc
        return tuple(records)


def _record_id(episode_id: str) -> str:
    import hashlib

    return "episode-" + hashlib.sha256(episode_id.encode("utf-8")).hexdigest()
