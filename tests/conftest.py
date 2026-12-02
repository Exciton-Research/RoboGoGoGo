"""Use double precision for numerical regression tests."""

import json
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

# Preserve retired implementation tests as historical files, outside current collection.

_retired = json.loads(Path(__file__).with_name("retired_tests.json").read_text())
collect_ignore = [str(Path(name).relative_to("tests")) for name in _retired["files"]]
