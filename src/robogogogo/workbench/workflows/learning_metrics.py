"""Bounded read-only learning curves and complete-line raw snapshots."""

import json
import math

MAX_BYTES = 8_000_000
MAX_ROWS = 50_000


def history(path, max_points=2000):
    if not 50 <= max_points <= 5000:
        raise ValueError("Choose 50 to 5000 chart points")
    size = path.stat().st_size if path.is_file() else 0
    offset = max(0, size - MAX_BYTES)
    raw = b""
    if size:
        with path.open("rb") as stream:
            stream.seek(offset)
            raw = stream.read(size - offset)
    lines = raw.splitlines()
    if offset and lines:
        lines = lines[1:]  # The byte window may start in a partial record.
    truncated = offset > 0 or len(lines) > MAX_ROWS
    rows, skipped = {}, 0
    for line in lines[-MAX_ROWS:]:
        try:
            value = json.loads(line)
            step = value.get("steps") if isinstance(value, dict) else None
            if (
                type(step) not in (int, float)
                or not math.isfinite(step)
                or step < 0
                or int(step) != step
            ):
                raise ValueError("Missing finite interaction count")
            row = {
                k: v
                for k, v in value.items()
                if len(k) <= 128 and type(v) in (int, float) and math.isfinite(v)
            }
            rows[int(step)] = row
        except (ValueError, TypeError, OverflowError):
            skipped += 1
    values = [rows[step] for step in sorted(rows)]
    available = len(values)
    if available > max_points:
        values = [values[round(i * (available - 1) / (max_points - 1))] for i in range(max_points)]
    return {
        "records": values,
        "available_records": available,
        "returned_records": len(values),
        "sampled": available > max_points,
        "truncated": truncated,
        "skipped_records": skipped,
        "source_bytes": size,
        "first_step": values[0]["steps"] if values else None,
        "last_step": values[-1]["steps"] if values else None,
    }


def raw_snapshot(path):
    """Open now and cap reads at the last complete line in this snapshot.

    An active learner may append later; those records belong to the next export.
    The original file is never changed or copied into the server's memory.
    """
    stream = path.open("rb")
    try:
        stream.seek(0, 2)
        size = stream.tell()
        stream.seek(max(0, size - MAX_BYTES))
        tail = stream.read(size - stream.tell())
        last = tail.rfind(b"\n")
        length = size - len(tail) + last + 1 if last >= 0 else 0
        stream.seek(0)
    except BaseException:
        stream.close()
        raise

    def chunks():
        try:
            remaining = length
            while remaining:
                data = stream.read(min(64_000, remaining))
                if not data:
                    break
                remaining -= len(data)
                yield data
        finally:
            stream.close()

    return chunks(), length
