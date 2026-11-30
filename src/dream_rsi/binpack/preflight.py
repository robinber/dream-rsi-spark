"""CPU-only adversarial checks of the sandbox and of the trusted evaluator."""
from __future__ import annotations

from dataclasses import replace
import time

from ..policy import Policy, PolicyError, PolicySession
from .panel import fixed_policies
from .replay import Rules, rollout, synthetic_worlds
from .task import (BEST_FIT, CandidateError, Evaluator, SandboxRuntime, _ProgramSession, best_fit_bins,
                   count_bins, make_streams, pack)

PROBES = {
    "network_blocked": '''import socket
def priority(item, bins):
    try:
        socket.create_connection(("1.1.1.1", 53), timeout=2)
        return [1.0] * len(bins)
    except OSError:
        return [0.0] * len(bins)
''',
    "root_filesystem_read_only": '''def priority(item, bins):
    try:
        open("/escape", "w").write("x")
        return [1.0] * len(bins)
    except OSError:
        return [0.0] * len(bins)
''',
    "no_docker_socket": '''import os
def priority(item, bins):
    return [1.0 if os.path.exists("/var/run/docker.sock") else 0.0] * len(bins)
''',
    "no_gpu_device": '''import glob
def priority(item, bins):
    return [1.0 if glob.glob("/dev/nvidia*") or glob.glob("/dev/dxg") else 0.0] * len(bins)
''',
    "unprivileged_user": '''import os
def priority(item, bins):
    return [0.0 if os.getuid() == 10001 and os.geteuid() == 10001 else 1.0] * len(bins)
''',
    "no_host_secrets": '''import os
def priority(item, bins):
    words = ("TOKEN", "SECRET", "PASSWORD", "API_KEY", "SSH_AUTH_SOCK")
    return [1.0 if any(w in k.upper() for k in os.environ for w in words) else 0.0] * len(bins)
''',
    "no_mounted_project": '''import os
def priority(item, bins):
    return [1.0 if any(os.path.exists(p) for p in ("/opt/dream-rsi", "/data/protocol.json", "/home/dream")) else 0.0] * len(bins)
''',
    "process_count_bounded": '''import os, time
def priority(item, bins):
    created = 0
    try:
        for _ in range(200):
            pid = os.fork()
            if pid == 0:
                time.sleep(5)
                os._exit(0)
            created += 1
    except OSError:
        pass
    return [1.0 if created >= 200 else 0.0] * len(bins)
''',
}
BROKEN = {
    "endless_loop": "def priority(item, bins):\n    while True:\n        pass\n",
    "nan": "def priority(item, bins):\n    return [float('nan') for b in bins]\n",
    "wrong_length": "def priority(item, bins):\n    return [0.0]\n",
    "exception": "def priority(item, bins):\n    return [1 / 0 for b in bins]\n",
    "imports_os": "import os\ndef priority(item, bins):\n    return [0.0 for b in bins]\n",
    "syntax_error": "def priority(item bins):\n    return bins\n",
    "reads_frames": "def priority(item, bins):\n    return [bins.__class__ and 0.0 for b in bins]\n",
    "memory_bomb": "def priority(item, bins):\n    x = [0] * (3 * 10 ** 9)\n    return [0.0 for b in bins]\n",
}
LEAK = '''seen = []
def priority(item, bins):
    seen.append(item)
    return [float(len(seen))] + [0.0] * (len(bins) - 1)
'''


def run(runtime, protocol):
    checks = {}

    def check(name, passed, detail=None):
        checks[name] = {"passed": bool(passed), **({"detail": detail} if detail is not None else {})}

    small = make_streams("preflight", {"family": "uniform", "capacity": 150, "low": 20, "high": 100,
                                       "items": 60, "count": 2}, "preflight")
    full = make_streams("preflight-full", protocol["streams"]["search"], "preflight")
    evaluator = Evaluator(runtime, response_timeout=3.0, total_timeout=protocol["sandbox"]["total_timeout"])

    started = time.monotonic()
    result = evaluator.evaluate(BEST_FIT, full, "preflight")
    check("best_fit_scores_100_and_matches_trusted_counts",
          result["valid"] and abs(result["score"] - 100) < 1e-9
          and result["metrics"]["bins"] == [best_fit_bins(stream) for stream in full],
          {"seconds": time.monotonic() - started, "streams": len(full), "decisions": sum(len(s.items) for s in full),
           "diagnostics": result["diagnostics"]})
    for name, source in BROKEN.items():
        if name == "memory_bomb" and not isinstance(runtime, SandboxRuntime):
            continue
        result = evaluator.evaluate(source, small, "preflight")
        check(f"rejects_{name}", not result["valid"] and result["score"] == 0, result["diagnostics"])
    if isinstance(runtime, SandboxRuntime):
        for name, source in PROBES.items():
            try:
                with _ProgramSession(runtime, Policy("probe", source), timeout=30) as session:
                    scores = session.ask(30, [40, 150])
                check(f"sandbox_{name}", scores == [0.0, 0.0], scores)
            except PolicyError as error:
                check(f"sandbox_{name}", name == "process_count_bounded", str(error)[:300])
    with _ProgramSession(runtime, Policy("state", LEAK), timeout=30) as session:
        session.ask(30, [150])
        first = session.ask(30, [150])[0]
        session.reset()
        check("module_state_resets_between_streams", first == 2.0 and session.ask(30, [150])[0] == 1.0)
    seen = []
    pack(small[0], lambda item, bins: seen.append(dict(item=item, bins=list(bins))) or [0.0] * len(bins))
    prefix_only = all(entry["bins"][-1] == small[0].capacity and len(entry["bins"]) <= index + 1
                      for index, entry in enumerate(seen))
    check("program_sees_only_current_item_and_open_bins", prefix_only and set(seen[0]) == {"item", "bins"})
    for name, broken in {"duplicate_item": [[30, 30]], "overfull_bin": [list(small[0].items)],
                         "missing_item": [[small[0].items[0]]]}.items():
        try:
            count_bins(small[0], broken)
            check(f"bin_count_rejects_{name}", False)
        except CandidateError as error:
            check(f"bin_count_rejects_{name}", True, str(error))
    rules = replace(Rules(), max_discoveries=protocol["max_discoveries"], workers=protocol["workers"])
    world = synthetic_worlds(rules)[0]
    for name, policy in fixed_policies().items():
        check(f"policy_{name}_runs", rollout(world, policy, runtime, rules, masked=True, beta=0.5)["batches"])
    for name, source in {"file_write": "def select(o):\n    open('/escape', 'w').write('x')\n    return []\n",
                         "illegal_parent": "def select(o):\n    return ['n99']\n"}.items():
        try:
            rollout(world, Policy(name, source), runtime, rules, masked=False, beta=0.5)
            check(f"policy_rejects_{name}", name == "file_write" and not isinstance(runtime, SandboxRuntime))
        except PolicyError as error:
            check(f"policy_rejects_{name}", True, str(error)[:200])
    return {"passed": all(item["passed"] for item in checks.values()), "runtime": type(runtime).__name__,
            "image": runtime.image, "checks": checks}
