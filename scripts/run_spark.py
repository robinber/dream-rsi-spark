#!/usr/bin/env python3
"""Build and run the bounded CUDA milestone on Spark, using temporary containers."""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile


def context_archive(project):
    content = io.BytesIO()
    with tarfile.open(fileobj=content, mode="w:gz") as archive:
        for path in sorted(project.rglob("*")):
            rel = path.relative_to(project)
            if not path.is_file() or path.is_symlink():
                continue
            if rel.parts[0] not in {"src", "tests"} and str(rel) not in {
                "Dockerfile", ".dockerignore", "pyproject.toml", "README.md", "LICENSE", "NOTICE"
            }:
                continue
            if rel.parts[0] in {"src", "tests"} and path.suffix not in {".py", ".cu", ".cuh", ".in"}:
                continue
            if any(part in {"__pycache__", "evidence", ".git", ".venv", "build", "dist"} for part in rel.parts):
                continue
            archive.add(path, arcname=str(rel), recursive=False)
    return content.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="spark")
    parser.add_argument("--image", default="dream-rsi-spark:milestone1")
    parser.add_argument("--output", type=Path, default=Path("evidence"))
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--build-only", action="store_true", help="build/pin the worker image without running the milestone benchmark")
    args = parser.parse_args()
    if not 3 <= args.repeats <= 10000:
        parser.error("repeats must be between 3 and 10000")
    project = Path(__file__).resolve().parents[1]
    args.output.mkdir(parents=True, exist_ok=True)

    def remote(argv, **kwargs):
        # Explicit argv locally and shell-quoted argv over SSH: no interpolation.
        return subprocess.run(["tailscale", "ssh", args.host, shlex.join(argv)], **kwargs)

    allocated = remote(["mktemp", "-d", "/tmp/dream-rsi-milestone1.XXXXXX"],
                       check=True, capture_output=True, text=True, timeout=30)
    directory = allocated.stdout.strip()
    if not re.fullmatch(r"/tmp/dream-rsi-milestone1\.[A-Za-z0-9]+", directory):
        raise RuntimeError("unexpected remote temporary directory")
    container_name = "dream-rsi-m1-" + directory.rsplit(".", 1)[1]
    try:
        print("Uploading an isolated build context…", file=sys.stderr)
        remote(["tar", "-xzf", "-", "-C", directory], input=context_archive(project), check=True, timeout=60)
        print("Building the CUDA image on Spark…", file=sys.stderr)
        with (args.output / "docker-build.log").open("w") as log:
            remote(["docker", "build", "-t", args.image, directory], check=True,
                   stdout=log, stderr=subprocess.STDOUT, text=True, timeout=1200)
        image_info = remote(["docker", "image", "inspect", args.image], check=True,
                            capture_output=True, text=True, timeout=30)
        image_data = json.loads(image_info.stdout)[0]
        provenance = {key: image_data.get(key) for key in ("Id", "RepoTags", "RepoDigests", "Architecture", "Os", "Created")}
        (args.output / "image.json").write_text(json.dumps(provenance, indent=2) + "\n")
        if args.build_only:
            print(json.dumps({"image": provenance, "evidence": str(args.output.resolve())}, indent=2))
            return 0
        inventory = remote(["nvidia-smi", "--query-gpu=name,driver_version,utilization.gpu", "--format=csv,noheader"],
                           check=True, capture_output=True, text=True, timeout=30)
        (args.output / "gpu-before.csv").write_text(inventory.stdout)
        print("Running correctness, timing, and rejection checks…", file=sys.stderr)
        result = remote([
            "docker", "run", "--rm", "--name", container_name,
            "--gpus", "all", "--network", "none", "--read-only",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--pids-limit", "128",
            "--memory", "8g", "--cpus", "8", "--tmpfs", "/tmp:rw,exec,size=2g",
            "--tmpfs", "/data:rw,size=16m,uid=10001,gid=10001,mode=700",
            "--env", "DREAM_RSI_IMAGE_ID=" + image_data["Id"], args.image,
            "benchmark", "--arch", "sm_121", "--repeats", str(args.repeats), "--json",
        ], capture_output=True, text=True, timeout=660)
        (args.output / "benchmark.stderr.log").write_text(result.stderr)
        (args.output / "benchmark.json").write_text(result.stdout)
        if result.stderr:
            print(result.stderr, file=sys.stderr, end="")
        report = json.loads(result.stdout)
        print(json.dumps({"passed": report["passed"], "comparison": report["comparison"],
                          "evidence": str(args.output.resolve())}, indent=2))
        return 0 if result.returncode == 0 and report["passed"] else 1
    finally:
        # Also clean up after interrupted SSH or a host-side timeout. The name is
        # unique to this invocation, and no unrelated container is touched.
        try:
            remote(["docker", "rm", "-f", container_name], capture_output=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(f"Could not confirm container cleanup for {container_name}: {exc}", file=sys.stderr)
        # Only remove the exact mktemp directory created by this invocation.
        # The image remains for reproduction; existing images are never pruned.
        remote(["rm", "-rf", "--", directory], check=True, timeout=30)


if __name__ == "__main__":
    raise SystemExit(main())
