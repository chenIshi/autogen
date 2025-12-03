import json
import os
import threading
from datetime import datetime, timezone
from typing import Sequence, Optional

from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.sdk.trace import ReadableSpan


def _ns_to_iso(ns: int) -> Optional[str]:
    if ns is None:
        return None
    return datetime.fromtimestamp(ns / 1e9, tz=timezone.utc).isoformat()


def _make_unique_path(base: str, add_timestamp: bool = True, include_pid: bool = True) -> str:
    """
    If base has an extension, insert timestamp before the extension.
    If no extension, append .jsonl.
    Example: base="traces.jsonl" -> traces_20251203T153000_1234.jsonl
    """
    root, ext = os.path.splitext(base)
    if ext == "":
        ext = ".jsonl"
    if not add_timestamp:
        return root + ext
    ts = datetime.now().strftime("%Y%m%dT%H%M%S")
    pid_part = f"_{os.getpid()}" if include_pid else ""
    return f"{root}_{ts}{pid_part}{ext}"


class FileSpanExporter(SpanExporter):
    """
    A simple SpanExporter that appends one JSON object per span to a file (JSON Lines).
    Creates a unique filename per run by default by appending a timestamp (and PID).
    """

    def __init__(self, path_or_base: str = "traces.jsonl", add_timestamp: bool = True, include_pid: bool = True, encoding: str = "utf-8"):
        self._path = _make_unique_path(path_or_base, add_timestamp=add_timestamp, include_pid=include_pid)
        self._encoding = encoding
        self._lock = threading.Lock()
        # open file in append mode
        os.makedirs(os.path.dirname(self._path) or ".", exist_ok=True)
        self._fp = open(self._path, "a", encoding=self._encoding)

    @property
    def path(self) -> str:
        """Return the actual file path being written to (helpful to print to console)."""
        return self._path

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        lines = []
        for sd in spans:
            # sd is a ReadableSpan
            trace_id = f"{getattr(sd.context, 'trace_id', 0):032x}"
            span_id = f"{getattr(sd.context, 'span_id', 0):016x}"
            parent_span_id = None
            parent = getattr(sd, "parent", None)
            if parent is not None and getattr(parent, "span_id", None):
                parent_span_id = f"{parent.span_id:016x}"

            record = {
                "name": sd.name,
                "trace_id": trace_id,
                "span_id": span_id,
                "parent_span_id": parent_span_id,
                "kind": str(sd.kind),
                "start_time": _ns_to_iso(getattr(sd, "start_time", None)),
                "end_time": _ns_to_iso(getattr(sd, "end_time", None)),
                "attributes": dict(sd.attributes or {}),
                "status": {
                    "status_code": getattr(getattr(sd, "status", None), "status_code", None),
                    "description": getattr(getattr(sd, "status", None), "description", None),
                },
                "events": [
                    {
                        "name": ev.name,
                        "timestamp": _ns_to_iso(getattr(ev, "timestamp", None)),
                        "attributes": dict(ev.attributes or {}),
                    }
                    for ev in getattr(sd, "events", []) or []
                ],
                "resource": dict(getattr(sd, "resource", None).attributes) if getattr(sd, "resource", None) else {},
            }
            lines.append(json.dumps(record, default=str))

        with self._lock:
            try:
                if lines:
                    self._fp.write("\n".join(lines) + "\n")
                    self._fp.flush()
            except Exception:
                return SpanExportResult.FAILURE

        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        try:
            with self._lock:
                if not self._fp.closed:
                    self._fp.close()
        except Exception:
            pass
