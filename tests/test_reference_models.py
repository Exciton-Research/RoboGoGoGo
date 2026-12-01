import json

import pytest
from robogogogo_sdk import BlobReference, PackageReference, bundle_schema, reference_schema


def test_references_reuse_existing_wire_fields_and_bundle_contract(tmp_path):
    assert reference_schema("package") == bundle_schema()["$defs"]["pin"]
    file = tmp_path / "weights.safetensors"
    file.write_bytes(b"Synthetic tensor fixture")
    blob = BlobReference.from_file(file)
    blob.verify_file(file)
    assert set(blob.to_dict()) == {"sha256", "bytes"}
    assert BlobReference.from_dict(json.loads(json.dumps(blob.to_dict()))) == blob
    file.write_bytes(b"Changed tensor fixture")
    with pytest.raises(ValueError, match="immutable reference"):
        blob.verify_file(file)


@pytest.mark.parametrize(
    "private",
    [
        {"tenant_id": "example"},
        {"bucket": "private-bucket"},
        {"url": "https://example.invalid/private"},
        {"path": "/local/cache"},
    ],
)
def test_storage_or_ownership_fields_cannot_enter_shared_references(private):
    with pytest.raises(ValueError, match="Invalid blob reference"):
        BlobReference.from_dict({"sha256": "a" * 64, "bytes": 1, **private})
    with pytest.raises(ValueError, match="Invalid package reference"):
        PackageReference.from_dict(
            {"id": "example/policy", "version": "0.1.0", "sha256": "a" * 64, **private}
        )


def test_package_reference_is_the_original_manifest_identity():
    from pathlib import Path

    from robogogogo_sdk.packages import sha256

    root = Path(__file__).resolve().parents[1] / "examples/packages/zero-policy"
    ref = PackageReference.from_directory(root)
    assert ref.to_dict() == {
        "id": "example/zero-policy",
        "version": "0.1.0",
        "sha256": sha256(root / "package.json"),
    }


def test_reference_validation_rejects_invalid_sizes_and_identity():
    with pytest.raises(ValueError):
        BlobReference("a" * 64, True)
    with pytest.raises(ValueError):
        BlobReference("a" * 64, -1)
    with pytest.raises(ValueError):
        PackageReference("policy", "latest", "a" * 64)
