"""Local provider credentials. Workflow exports contain provider names, never keys."""

import json
import os
import threading
from pathlib import Path

PROVIDERS = {
    "openai": {
        "name": "OpenAI",
        "environment": "OPENAI_API_KEY",
        "url": "https://api.openai.com/v1/responses",
    },
    "anthropic": {
        "name": "Anthropic / Claude",
        "environment": "ANTHROPIC_API_KEY",
        "url": "https://api.anthropic.com/v1/messages",
    },
}


class Connections:
    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.RLock()

    def _read(self):
        if not self.path.is_file():
            return {}
        return json.loads(self.path.read_text())

    def get(self, provider):
        if provider not in PROVIDERS:
            raise ValueError("Choose OpenAI or Anthropic")
        with self.lock:
            local = self._read().get(provider, {})
        key = local.get("key") or os.environ.get(PROVIDERS[provider]["environment"], "")
        return {"key": key, "model": local.get("model", "")}

    def public(self):
        with self.lock:
            local = self._read()
            return [
                {
                    "id": name,
                    "name": value["name"],
                    "configured": bool(self.get(name)["key"]),
                    "model": self.get(name)["model"],
                    "environment": value["environment"],
                    "source": "local workspace"
                    if local.get(name, {}).get("key")
                    else "environment"
                    if os.environ.get(value["environment"])
                    else "not configured",
                }
                for name, value in PROVIDERS.items()
            ]

    def update(self, provider, value):
        if (
            provider not in PROVIDERS
            or not isinstance(value, dict)
            or set(value) - {"key", "model"}
        ):
            raise ValueError("Connection accepts only a key and model for a known provider")
        if any(
            not isinstance(v, str) or len(v) > 4096 or "\n" in v or "\r" in v
            for v in value.values()
        ):
            raise ValueError("Use single-line connection values")
        with self.lock:
            entries = self._read()
            current = entries.setdefault(provider, {})
            for field, text in value.items():
                if field == "key" and not text.strip():
                    continue  # A blank password field preserves the stored key.
                current[field] = text.strip()
            self._write(entries)
        return self.public()

    def remove(self, provider):
        if provider not in PROVIDERS:
            raise ValueError("Unknown provider")
        with self.lock:
            entries = self._read()
            entries.pop(provider, None)
            self._write(entries)
        return self.public()

    def _write(self, entries):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        os.chmod(temporary, 0o600)
        with os.fdopen(descriptor, "w") as output:
            json.dump(entries, output)
        temporary.replace(self.path)
