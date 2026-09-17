"""Dream-RSI section 3 on CUDA: benchmark, full loop, and frozen replay."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import sys

from . import __version__
from .gpu import CudaEvaluator, seed_source, variant_source


def benchmark(evaluator, include_negative_checks=True):
    candidates = {"seed": seed_source(), "parallel_256x4": variant_source(256, 4)}
    results = {}
    for name, source in candidates.items():
        print(f"Checking and measuring {name}…", file=sys.stderr, flush=True)
        results[name] = evaluator.evaluate(source)

    negative = {}
    if include_negative_checks:
        base = candidates["seed"]
        original = "output[0] = partial[0];"
        if original not in base:
            raise RuntimeError("baseline changed: update negative test injection explicitly")
        mutations = {
            "wrong_result": (base.replace(original, "output[0] = -1.0f;"), "incorrect sum"),
            "output_overwrite": (base.replace(original, "{ output[0] = partial[0]; output[1] = 42.0f; }"),
                                 "sentinel overwritten"),
            "compile_error": ("this is not valid CUDA;", "compilation failed"),
        }
        for name, (source, expected_diagnostic) in mutations.items():
            print(f"Checking rejection of {name}…", file=sys.stderr, flush=True)
            result = evaluator.evaluate(source)
            negative[name] = {"passed": not result["valid"] and expected_diagnostic in result["diagnostics"],
                              "expected_diagnostic": expected_diagnostic, "result": result}

    valid = all(item["valid"] for item in results.values())
    ratios = []
    if valid:
        seed_rows = results["seed"]["metrics"]["timings"]
        variant_rows = results["parallel_256x4"]["metrics"]["timings"]
        for base, variant in zip(seed_rows, variant_rows):
            if base["n"] != variant["n"]:
                raise ValueError("cannot compare different workloads")
            ratios.append({"n": base["n"], "seed_ms": base["median_ms"],
                           "parallel_ms": variant["median_ms"],
                           "seed_over_parallel": base["median_ms"] / variant["median_ms"]})

    return {
        "schema_version": 1,
        "milestone": "cuda_evaluator",
        "version": __version__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host_architecture": platform.machine(),
        "python_version": platform.python_version(),
        "container_image_id": os.environ.get("DREAM_RSI_IMAGE_ID"),
        "passed": valid and all(test["passed"] for test in negative.values()),
        "agent_calls": 0,
        "candidate_origin": "handwritten; no model generation or policy learning",
        "timing_scope": "Synchronized host launch latency, including launch/event/synchronization overhead; excludes compilation, allocation, and host-device transfers",
        "candidates": results,
        "negative_checks": negative,
        "comparison": ratios,
        "limitations": [
            "This is evaluator validation, not a Dream-RSI result or generalization experiment.",
            "The seed is an intentionally simple single-block baseline, not an optimized library.",
            "FP32 results use atol=1e-6 and rtol=5e-4 against an FP64 CPU reference.",
            "Finite checks cannot prove arbitrary candidate correctness or prevent benchmark tampering.",
            "Timing varies with clocks, temperature, and external GPU activity.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    smoke = sub.add_parser("benchmark", help="validate two handwritten kernels and evaluator rejections")
    smoke.add_argument("--nvcc", default="nvcc")
    smoke.add_argument("--arch", default="native")
    smoke.add_argument("--repeats", type=int, default=30)
    smoke.add_argument("--timeout", type=float, default=120)
    smoke.add_argument("--output", type=Path)
    smoke.add_argument("--json", action="store_true", help="emit the complete machine-readable report")
    smoke.add_argument("--skip-negative-checks", action="store_true")
    run = sub.add_parser("run", help="run the online/replay/revision loop using local Qwen and Spark Docker")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--host", default="spark", help="SSH destination, or local for Docker on this host")
    run.add_argument("--image", default="dream-rsi-spark:loop")
    run.add_argument("--base-url", default="http://127.0.0.1:18000/v1")
    run.add_argument("--model", default="Qwen/Qwen3.8-27B-FP8")
    run.add_argument("--agent-timeout", type=float, default=1800,
                     help="timeout in seconds for each model request (default: 1800)")
    run.add_argument("--cycles", type=int, default=2)
    run.add_argument("--workers", type=int, default=2)
    run.add_argument("--online-rounds", type=int, default=3)
    run.add_argument("--replay-rounds", type=int, default=3)
    run.add_argument("--versions", type=int, default=2, help="total versions including incumbent")
    run.add_argument("--beta1", type=float, default=0.01)
    run.add_argument("--beta2", type=float, default=0.01)
    run.add_argument("--repeats", type=int, default=10)
    run.add_argument("--no-fixed-baseline", action="store_true")
    replay_parser = sub.add_parser("replay", help="evaluate a policy against archived worlds without LLM or GPU")
    replay_parser.add_argument("--run", type=Path, required=True)
    replay_parser.add_argument("--policy", type=Path, required=True)
    replay_parser.add_argument("--output", type=Path, required=True)
    replay_parser.add_argument("--host", default="spark", help="SSH destination, or local for Docker on this host")
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            from .agents import QwenAgent
            from .core import Config
            from .remote import SparkRuntime
            from .run import execute
            config = Config(workers=args.workers, online_rounds=args.online_rounds,
                            replay_rounds=args.replay_rounds, versions=args.versions,
                            beta1=args.beta1, beta2=args.beta2)
            if (args.output / "run.json").exists():
                raise ValueError("output already contains a run; choose a new directory")
            if args.cycles < 1:
                raise ValueError("cycles must be positive")
            runtime = SparkRuntime(host=args.host, image=args.image, repeats=args.repeats)
            runtime.pin_image()
            agent = QwenAgent(base_url=args.base_url, model=args.model, log_dir=args.output / "agent_calls",
                              timeout=args.agent_timeout)
            report = execute(args.output, args.cycles, config, runtime, agent,
                             fixed_baseline=not args.no_fixed_baseline)
            print(json.dumps({"status": report["status"], "comparisons": report["comparisons"],
                              "output": str(args.output.resolve())}, indent=2))
            return 0
        if args.command == "replay":
            from .core import Config, evaluate_policy
            from .policy import Policy
            from .remote import SparkRuntime
            from .run import load_history, save
            manifest = json.loads((args.run / "run.json").read_text())
            config = Config(**manifest["config"])
            runtime = SparkRuntime(host=args.host, image=manifest["runtime"]["image"])
            runtime.pin_image()
            policy = Policy(args.policy.stem, args.policy.read_text())
            result = evaluate_policy(policy, load_history(args.run / "worlds"), config, runtime)
            save(args.output, result)
            print(json.dumps(result, indent=2))
            return 0
        evaluator = CudaEvaluator(nvcc=args.nvcc, arch=args.arch, timeout=args.timeout, repeats=args.repeats)
        report = benchmark(evaluator, not args.skip_negative_checks)
        serialized = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(serialized, encoding="utf-8")
        if args.json:
            print(serialized, end="")
        else:
            print("GPU evaluator: " + ("PASS" if report["passed"] else "FAIL"))
            for name, result in report["candidates"].items():
                print(f"  {name}: {'PASS' if result['valid'] else 'FAIL'}")
                if not result["valid"]:
                    print(result["diagnostics"])
            for row in report["comparison"]:
                print(f"  n={row['n']}: seed={row['seed_ms']:.6f} ms, "
                      f"parallel={row['parallel_ms']:.6f} ms, ratio={row['seed_over_parallel']:.2f}x")
            for name, test in report["negative_checks"].items():
                print(f"  Reject {name}: {'PASS' if test['passed'] else 'FAIL'}")
            if args.output:
                print(f"Full evidence: {args.output}")
        return 0 if report["passed"] else 1
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
