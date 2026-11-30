"""Report real checkpoint files while the Hub client is busy downloading."""

import json
import threading
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def checkpoint_progress(directory, output, *, approximate_bytes=None, interval=2):
    directory, output = Path(directory), Path(output)
    stopped = threading.Event()

    def publish(phase="preparing_model"):
        count = 0
        for path in directory.rglob("*"):
            if path.suffix in (".safetensors", ".incomplete"):
                try:
                    stat = path.stat()
                    count += (
                        min(stat.st_size, getattr(stat, "st_blocks", 0) * 512)
                        if path.suffix == ".incomplete" and hasattr(stat, "st_blocks")
                        else stat.st_size
                    )
                except FileNotFoundError:
                    pass  # A completed download can be renamed during this scan.
        packet = {
            "phase": phase,
            "bytes_on_disk": count,
            "approximate_bytes": approximate_bytes,
        }
        pending = output.with_suffix(".tmp")
        pending.write_text(json.dumps(packet))
        pending.replace(output)

    def watch():
        while not stopped.wait(interval):
            publish()

    output.parent.mkdir(parents=True, exist_ok=True)
    publish()
    thread = threading.Thread(target=watch, name="checkpoint-progress", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stopped.set()
        thread.join()
    publish("model_ready")
