"""Exceptions of the ingest stage."""

from __future__ import annotations


class IngestError(Exception):
    """Base class: something in ingest failed."""


class IngestConfigError(IngestError):
    """config/ingest.yaml is missing, malformed or invalid."""


class UnsafeOutputError(IngestError):
    """An output path would be inside a read-only source folder. Nothing is written."""


class SourceChangedError(IngestError):
    """A source file's size or mtime changed (or it vanished) during a scan."""


class ProbeError(IngestError):
    """ffprobe could not read a file (timeout, bad exit code, bad JSON, no video stream)."""


class ProxyError(IngestError):
    """ffmpeg could not make a valid proxy."""
