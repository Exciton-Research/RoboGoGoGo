"""Bundle the static Next.js export for Python-only installation and launch."""

import hashlib
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    source = ROOT / "studio/out"
    if not (source / "workbench/index.html").is_file():
        raise SystemExit("Build the Next.js workflow editor first.")
    target = ROOT / "src/robogogogo/workbench/workflows/ui.zip"
    # Readers can launch the app while development rebuilds its bundled frontend.
    with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
        pending = Path(temporary) / "ui.zip"
        with zipfile.ZipFile(
            pending, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
        ) as archive:
            for path in sorted(source.rglob("*")):
                if path.is_file():
                    name = path.relative_to(source).as_posix()
                    member = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
                    member.compress_type = zipfile.ZIP_DEFLATED
                    member.external_attr = 0o644 << 16
                    archive.writestr(member, path.read_bytes())
        pending.replace(target)
    print(f"Bundled UI: {target.relative_to(ROOT)} ({target.stat().st_size:,} bytes)")
    print(f"SHA256: {hashlib.sha256(target.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
