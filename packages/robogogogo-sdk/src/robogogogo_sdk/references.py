"""Storage-independent identities shared by filesystems and service adapters."""

from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator

from .packages import manifest_schema, sha256, verify_package


def reference_schema(kind):
    """Reuse the existing package-v1 contract; no provider-specific fields."""
    schema = manifest_schema()
    if kind == "blob":
        return schema["properties"]["files"]["additionalProperties"]
    if kind == "package":
        return schema["properties"]["dependencies"]["items"]
    raise ValueError("Choose a blob or package reference")


@lru_cache(maxsize=2)
def _validator(kind):
    return Draft202012Validator(reference_schema(kind))


def _validate(kind, value):
    errors = list(_validator(kind).iter_errors(value))
    if errors:
        raise ValueError(f"Invalid {kind} reference: {errors[0].message}")


@dataclass(frozen=True)
class BlobReference:
    sha256: str
    bytes: int

    def __post_init__(self):
        _validate("blob", self.to_dict())

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        _validate("blob", value)
        return cls(**value)

    @classmethod
    def from_file(cls, path):
        path = Path(path).expanduser()
        return cls(sha256(path), path.stat().st_size)

    def verify_file(self, path):
        path = Path(path).expanduser()
        if path.stat().st_size != self.bytes or sha256(path) != self.sha256:
            raise ValueError("Blob contents differ from their immutable reference")


@dataclass(frozen=True)
class PackageReference:
    id: str
    version: str
    sha256: str

    def __post_init__(self):
        _validate("package", self.to_dict())

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        _validate("package", value)
        return cls(**value)

    @classmethod
    def from_directory(cls, root):
        root = Path(root).expanduser().resolve()
        identity = sha256(root / "package.json")
        manifest = verify_package(root, expected=identity)
        return cls(manifest["id"], manifest["version"], identity)
