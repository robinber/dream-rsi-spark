import json
import re
import subprocess
from pathlib import Path

evidence = Path('outputs/dream-rsi/evidence')
output = evidence / 'spark-standalone-20260917'
output.mkdir(parents=True, exist_ok=True)
image = json.loads((evidence / 'standalone-image/image.json').read_text())['Id']
assert re.fullmatch(r'sha256:[0-9a-f]{64}', image)
configuration = {
    'image': image,
    'name': 'dream-rsi-driver-20260917',
    'model_deployment': json.loads((evidence / 'qwen-server/server.json').read_text()),
    'model_restart': json.loads((evidence / 'qwen-server/restart-low.json').read_text()),
}
remote = '''
import json, os, subprocess, tempfile, urllib.request
from pathlib import Path
from datetime import datetime, timezone
configuration = CONFIGURATION
name, image = configuration['name'], configuration['image']
existing = subprocess.run(['docker','inspect',name],capture_output=True,text=True)
assert existing.returncode != 0, 'Driver already exists: inspect it rather than launching a duplicate.'
resolved = subprocess.run(['docker','image','inspect','--format','{{.Id}}',image],capture_output=True,text=True,check=True).stdout.strip()
assert resolved == image
assert urllib.request.urlopen('http://127.0.0.1:18000/health',timeout=10).status == 200
metrics = urllib.request.urlopen('http://127.0.0.1:18000/metrics',timeout=10).read().decode()
for line in metrics.splitlines():
    if line.startswith(('vllm:num_requests_running{','vllm:num_requests_waiting{')):
        assert float(line.rsplit(' ',1)[1]) == 0, 'Qwen is busy before the new experiment.'
directory = Path(tempfile.mkdtemp(prefix='dream-rsi-standalone-',dir='/var/tmp'))
arguments = ['docker','run','-d','--init','--name',name,
    '--user',f'{os.getuid()}:{os.getgid()}',
    '--group-add',str(os.stat('/var/run/docker.sock').st_gid),
    '--runtime','runc','--env','NVIDIA_VISIBLE_DEVICES=void',
    '--network','host','--read-only','--cap-drop','ALL',
    '--security-opt','no-new-privileges','--pids-limit','128',
    '--memory','1g','--cpus','2','--tmpfs','/tmp:rw,noexec,size=64m',
    '--mount','type=bind,source=/usr/bin/docker,target=/usr/bin/docker,readonly',
    '--mount','type=bind,source=/var/run/docker.sock,target=/var/run/docker.sock',
    '--mount',f'type=bind,source={directory},target=/data',
    image,'run','--host','local','--image',image,'--output','/data',
    '--cycles','2','--workers','2','--online-rounds','2','--replay-rounds','2',
    '--versions','2','--beta1','0.01','--beta2','0.01','--repeats','10',
    '--agent-timeout','1800']
record = {'host':'spark','started_utc':datetime.now(timezone.utc).isoformat(),
    'name':name,'image':image,'output_directory':str(directory),
    'command':arguments,'configuration':configuration,
    'scope':'Only this trusted orchestrator receives the Docker socket. Generated code runs in separate workers without these mounts.'}
(directory/'driver.json').write_text(json.dumps(record,indent=2)+'\\n')
result = subprocess.run(arguments,capture_output=True,text=True,check=True,timeout=30)
record['container_id'] = result.stdout.strip()
(directory/'driver.json').write_text(json.dumps(record,indent=2)+'\\n')
print(json.dumps(record))
'''.replace('CONFIGURATION', repr(configuration))
result = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
                         'spark','python3 -'],
                        input=remote,capture_output=True,text=True,timeout=60)
if result.returncode:
    (output/'launch-error.log').write_text(result.stdout+result.stderr)
    raise RuntimeError('Driver launch failed; inspect the named container before retrying.')
record = json.loads(result.stdout)
(output/'driver.json').write_text(json.dumps(record,indent=2)+'\n')
(output/'invocation.py').write_text(Path(__file__).read_text())
print(json.dumps({'name':record['name'],'container_id':record['container_id'],
                  'output_directory':record['output_directory']},indent=2))
