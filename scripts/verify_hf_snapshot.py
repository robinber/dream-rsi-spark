#!/usr/bin/env python3
"""Recompute the content hash of every file of a Hugging Face cache snapshot.

Each snapshot entry links to a blob named by its Hub identity: SHA-256 for large files,
Git SHA-1 for the others. Recent clients link that blob to a shared store again, so only
the first link carries the identity. Standard library only.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import sys


def verify(snapshot):
    shards = checked = size = 0
    for path in sorted(item for item in snapshot.rglob("*") if item.is_file()):
        expected = Path(os.readlink(path)).name if path.is_symlink() else ""
        if re.fullmatch(r"[0-9a-f]{64}", expected):
            content = hashlib.sha256()
        elif re.fullmatch(r"[0-9a-f]{40}", expected):
            content = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
        else:
            raise ValueError(f"{path.name} is not a link to a content-addressed blob")
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                content.update(chunk)
        if content.hexdigest() != expected:
            raise ValueError(f"content hash mismatch: {path.name}")
        checked += 1
        size += path.stat().st_size
        shards += path.suffix == ".safetensors"
    if not checked:
        raise ValueError(f"empty snapshot: {snapshot}")
    return {"snapshot": snapshot.name, "files": checked, "safetensors": shards, "bytes": size, "verified": True}


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1])), indent=2))
