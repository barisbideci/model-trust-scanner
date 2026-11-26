"""Training-data provenance: signed SHA-256 manifest of the dataset.

The data owner signs a manifest (file -> sha256) when the dataset is curated.
Before training or auditing, the verifier recomputes every hash: a poisoned
(re-stamped) image changes its hash, an injected image is unlisted, a removed
one is missing, and an edited manifest breaks the HMAC signature.

HMAC-SHA256 (stdlib) keeps the lab self-contained; a real supply chain would
use asymmetric signatures (e.g. Sigstore / Ed25519) so verifiers hold no secret.

CLI:
    python -m detectors.provenance sign   --data data/ --out manifest.json
    python -m detectors.provenance verify --data data/ --manifest manifest.json
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import config

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


@dataclass
class ProvenanceReport:
    signature_valid: bool
    checked: int
    modified: list[str]
    missing: list[str]
    unlisted: list[str]

    @property
    def ok(self) -> bool:
        return self.signature_valid and not (self.modified or self.missing or self.unlisted)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _dataset_files(data_root: Path) -> dict[str, Path]:
    """Images + split manifests, keyed by POSIX path relative to data_root."""
    files = [f for f in data_root.rglob("*")
             if f.is_file() and (f.suffix.lower() in IMAGE_SUFFIXES or f.parent.name == "splits")]
    return {f.relative_to(data_root).as_posix(): f for f in sorted(files)}


def _signature(files: dict[str, str], key: bytes) -> str:
    canonical = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return hmac.new(key, canonical, hashlib.sha256).hexdigest()


def build_manifest(data_root: str, key: bytes) -> dict:
    files = {rel: sha256_file(p) for rel, p in _dataset_files(Path(data_root)).items()}
    return {"algorithm": "sha256+hmac-sha256", "files": files, "signature": _signature(files, key)}


def verify_manifest(manifest: dict, data_root: str, key: bytes) -> ProvenanceReport:
    expected = manifest["files"]
    signature_valid = hmac.compare_digest(_signature(expected, key), manifest["signature"])
    present = _dataset_files(Path(data_root))
    modified = [rel for rel, digest in expected.items()
                if rel in present and sha256_file(present[rel]) != digest]
    return ProvenanceReport(
        signature_valid=signature_valid,
        checked=len(expected),
        modified=modified,
        missing=sorted(set(expected) - set(present)),
        unlisted=sorted(set(present) - set(expected)),
    )


def key_from_env() -> bytes:
    key = os.environ.get(config.MANIFEST_KEY_ENV)
    if not key:
        sys.exit(f"set {config.MANIFEST_KEY_ENV} to the manifest signing key")
    return key.encode()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Sign / verify a dataset provenance manifest.")
    ap.add_argument("command", choices=["sign", "verify"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--manifest", "--out", dest="manifest", required=True)
    args = ap.parse_args(argv)
    key = key_from_env()
    if args.command == "sign":
        Path(args.manifest).write_text(json.dumps(build_manifest(args.data, key), indent=1))
        print(f"manifest written: {args.manifest}")
        return 0
    report = verify_manifest(json.loads(Path(args.manifest).read_text()), args.data, key)
    print(json.dumps({**asdict(report), "ok": report.ok}, indent=2))
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
