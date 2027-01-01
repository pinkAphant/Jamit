"""Run the pinned image CAD pilot on this workstation using its CUDA torch."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime

home=Path(__file__).resolve().parents[1]
root=home/'exports/catalog'
work=root/'local-q35'
python=work/'env/Scripts/python.exe'
trainer=root/'pr5-e1c6a69.py'
if hashlib.sha256(trainer.read_bytes()).hexdigest()!='ccc9cff19c9270038fde888ae60e11b701615e619961798aded97682faea6bfc':
    raise SystemExit('Unexpected trainer revision')
if not python.exists():
    cuda=home.parent/'CubicWave/.venv-train-cu128'
    subprocess.run(['uv','venv','--python',cuda/'Scripts/python.exe',work/'env'],check=True)
    subprocess.run(['uv','pip','install','--python',python,'transformers==5.27.1','pillow'],check=True)
    (work/'env/Lib/site-packages/cuda.pth').write_text(str(cuda/'Lib/site-packages')+'\n')
env=dict(os.environ,PYTHONUTF8='1',PYTHONUNBUFFERED='1',MAX_LENGTH='2048',
         HF_HOME=str(home.parent/'AI/caches/huggingface'),HF_HUB_OFFLINE='0',
         BASE_MODEL='Qwen/Qwen3.5-2B',BASE_REVISION='15852e8c16360a2fea060d615a32b45270f8a8fc')
env.pop('PYTHONPATH',None)
run=work/datetime.now().strftime('%Y%m%d-%H%M%S')
run.mkdir()
print('Pilot output:',run,flush=True)
with (run/'training.log').open('w',encoding='utf8') as log:
    for args in [[home/'conversion/smoke_local_q35.py'], [home/'conversion/still_q35.py','--data',root/'clean','--steps','32']]:
        with subprocess.Popen([python,*args],cwd=run,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              encoding='utf8',errors='replace') as process:
            for line in process.stdout:
                log.write(line);log.flush()
                print(line.rstrip().encode(sys.stdout.encoding,'replace').decode(sys.stdout.encoding),flush=True)
        if process.returncode:sys.exit(process.returncode)
import json
adapter=run/'kolmo-adapter'
report=json.loads((adapter/'run.json').read_text())
if report['steps']!=32 or not report['examples'].get('vision_python') or not any(adapter.glob('adapter_model.*')):
    raise SystemExit('Incomplete image training. See training.log.')
print('Completed',adapter)
