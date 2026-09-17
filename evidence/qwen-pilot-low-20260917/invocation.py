from pathlib import Path
import json
from dream_rsi.agents import QwenAgent
from dream_rsi.core import Config
from dream_rsi.remote import SparkRuntime
from dream_rsi.run import execute

output=Path('outputs/dream-rsi/evidence/qwen-pilot-low-20260917')
output.mkdir(parents=True,exist_ok=True)
assert not (output/'run.json').exists()
server=Path('outputs/dream-rsi/evidence/qwen-server/server.json')
(output/'deployment.json').write_text(server.read_text())
(output/'server-restart.json').write_text(Path('outputs/dream-rsi/evidence/qwen-server/restart-low.json').read_text())
(output/'invocation.py').write_text(Path(__file__).read_text())
runtime=SparkRuntime(image="dream-rsi-spark:loop-low",repeats=10)
runtime.pin_image()
agent=QwenAgent(log_dir=output/'agent_calls',timeout=1800)
config=Config(workers=2,online_rounds=2,replay_rounds=2,versions=2,beta1=0.01,beta2=0.01)
report=execute(output,2,config,runtime,agent,fixed_baseline=True)
print(json.dumps({'status':report['status'],'comparisons':report['comparisons'],
                  'calls':report['agent_calls'],'output':str(output.resolve())},indent=2))
