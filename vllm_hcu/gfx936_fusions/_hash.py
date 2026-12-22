# SPDX-License-Identifier: Apache-2.0
"""File fingerprints shared by the binary and model compatibility checks."""

import hashlib
from pathlib import Path


def sha256_file(path: str | Path) -> str:
    """Hash a file without loading the entire binary into memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()
