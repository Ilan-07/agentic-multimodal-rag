"""Shared, user-facing error types."""

from __future__ import annotations


class PipelineError(Exception):
    """A user-facing error with a friendly, actionable message."""


class IngestError(PipelineError):
    """Raised when a file cannot be ingested (unsupported, corrupt, empty)."""
