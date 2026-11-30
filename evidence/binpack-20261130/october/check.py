"""Cross-check sealed October cell trajectories with unmodified upstream TraceEnv and eval.py.

Trusted replay artifact only. No program or policy source from the model is imported here.
"""
import json
import math
import os
from pathlib import Path
import sys
import time

from dream_rsi.learning.heuristic_search.eval import run_beta_sweep

def load(path):
    return json.loads(path.read_text())

def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")

def raw_cell(node):
    result = node["result"]
    return {"evaluated": True, "combined_score": result["score"], "n_valid": int(result["valid"]),
            "n_total": 1, "error": None if result["valid"] else result.get("diagnostics") or "invalid"}

def export(world, directory):
    root, *rest = world["nodes"]
    mapped = {}
    branches = 0
    nodes = []
    for src in rest:
        parent = mapped.get(src["parent"])
        if parent is None:
            assert src["parent"] == root["id"]
            b, a = branches, 0
            branches += 1
        else:
            b, a = parent["branch"], parent["attempt"] + 1
        row = {"id":f"b{b}_a{a}", "path":"", "branch":b, "attempt":a,
               "parent_id":parent["id"] if parent else None, "raw":raw_cell(src)}
        mapped[src["id"]] = row
        nodes.append(row)
    directory.mkdir(exist_ok=True)
    target = directory / "raw_scores.json"
    save(target, {"version":1,"workspace":"local-binpack","exported_at":"", "n_problems":1,
                  "baseline":raw_cell(root),"nodes":nodes})
    return target

POLICY = """from pathlib import Path
import json
from dream_rsi.policy.api import LLMDesignedMethod, SimResult, finalize_result

class OptimalPolicy(LLMDesignedMethod):
    def solve(self, env, budget=None):
        schedules = json.loads(Path(__file__).with_suffix('.json').read_text())
        rounds = schedules[str(self.config['beta'])]
        result = SimResult()
        for cells in rounds:
            ids = [f'b{b}_a{a}' for b, a in cells]
            if ids:
                env.probe_batch(ids, on_reveal=lambda _: result.curve.append((env.budget_spent, env.best_so_far)))
        return finalize_result(env, result)
"""

def validate(world, predictions, out):
    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    trace = export(world, out/"ranking")
    rows = {}
    for name, prediction in predictions.items():
        details = prediction.get("october_detail")
        if details is None:
            rows[name] = {"undefined_reason":prediction.get("error","missing October trajectory")}
            continue
        schedules = {str(row["beta"]):row["cells"] for row in details["trajectories"]}
        stub = out / f"{name}.py"
        stub.write_text(POLICY)
        save(stub.with_suffix(".json"), schedules)
        result = run_beta_sweep(stub,pool_dir=None,trace_src=trace,target_spec="101",betas=[0.,.25,.5,.75,1.])
        save(out/f"{name}.upstream.json", result)
        expectation = prediction["october_official_returned_reward"]
        actual = result["pareto"]["reward"]
        statuses = [row.get("status") for row in result["grid"]]
        pairs = list(zip(details["grid"],result["grid"]))
        fields = ("best","total_budget","effective_sequential_rounds","batch_sizes","run_best","n_evaluated")
        agree = []
        for left, right in pairs:
            if left["status"] != "ok" or right["status"] != "ok":
                agree.append(False)
                continue
            l, r = left["per_trace"][0], right["per_trace"][0]
            agree.append(all(l[k] == r[k] for k in fields))
        rows[name] = {"adapter_reward":expectation,"upstream_reward":actual,"statuses":statuses,
                      "per_beta_agreement":agree,"agree":len(agree)==5 and all(agree) and abs(expectation-actual)<1e-12}
    summary={"elapsed_cpu_wall_s":time.monotonic()-start,"upstream_commit":"8ec35bd2538220517ce1bfca4282db21b8c518db",
             "scope":"Legality, exposures and score under recorded action batches. Does not independently choose actions.", "policies":rows}
    save(out/"crosscheck.json",summary)
    print(json.dumps(summary,indent=2))
    assert all(r.get("agree",False) for r in rows.values())

if __name__ == "__main__":
    os.environ["DRSI_REPLAY_MAX_WORKERS"] = "2"
    if sys.argv[1] == "--fixture":
        root = {"id":"root","parent":None,"result":{"valid":True,"score":100}}
        nodes = [root]
        for name, parent, score in (("n1","root",98),("n2","root",96),("n3","n1",105),("n4","n2",104)):
            nodes.append({"id":name,"parent":parent,"result":{"valid":True,"score":score}})
        betas = [0.,.25,.5,.75,1.]
        rows = [{"status":"ok","per_trace":[{"best":105,"total_budget":3,"effective_sequential_rounds":2,
                 "batch_sizes":[2,1],"run_best":105,"n_evaluated":4}]} for _ in betas]
        traces=[{"beta":b,"cells":[[[0,0],[1,0]],[[0,1]]]} for b in betas]
        pred={"october_detail":{"grid":rows,"trajectories":traces},"october_official_returned_reward":.25-.05*2/3}
        validate({"nodes":nodes},{"known":pred},Path(sys.argv[2]))
    else:
        block, out = Path(sys.argv[1]), Path(sys.argv[2])
        validate(load(block/"archives/ranking.json")["world"], load(block/"sealed.json")["predictions"], out)
