import json

import pytest

from detectors import provenance

KEY = b"lab-key"


@pytest.fixture
def dataset(tmp_path):
    for ident in ("a", "b"):
        (tmp_path / "aligned" / ident).mkdir(parents=True)
        for i in range(2):
            (tmp_path / "aligned" / ident / f"{ident}_{i}.jpg").write_bytes(f"{ident}{i}".encode())
    (tmp_path / "splits").mkdir()
    (tmp_path / "splits" / "train.json").write_text(json.dumps([{"path": "x", "identity": "a"}]))
    return tmp_path


def test_untouched_dataset_verifies(dataset):
    # Arrange
    manifest = provenance.build_manifest(str(dataset), KEY)
    # Act
    report = provenance.verify_manifest(manifest, str(dataset), KEY)
    # Assert
    assert report.ok
    assert report.checked == 5


def test_modified_injected_and_removed_files_are_caught(dataset):
    # Arrange
    manifest = provenance.build_manifest(str(dataset), KEY)
    (dataset / "aligned" / "a" / "a_0.jpg").write_bytes(b"re-stamped")
    (dataset / "aligned" / "b" / "b_9.jpg").write_bytes(b"injected")
    (dataset / "aligned" / "b" / "b_1.jpg").unlink()
    # Act
    report = provenance.verify_manifest(manifest, str(dataset), KEY)
    # Assert
    assert not report.ok
    assert report.modified == ["aligned/a/a_0.jpg"]
    assert report.unlisted == ["aligned/b/b_9.jpg"]
    assert report.missing == ["aligned/b/b_1.jpg"]


def test_tampered_manifest_breaks_signature(dataset):
    # Arrange
    manifest = provenance.build_manifest(str(dataset), KEY)
    (dataset / "aligned" / "a" / "a_0.jpg").write_bytes(b"re-stamped")
    manifest["files"]["aligned/a/a_0.jpg"] = provenance.sha256_file(dataset / "aligned" / "a" / "a_0.jpg")
    # Act
    report = provenance.verify_manifest(manifest, str(dataset), KEY)
    # Assert
    assert not report.signature_valid
    assert not report.modified
