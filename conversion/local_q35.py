"""Train a fresh Qwen3.5-2B CAD adapter on the local GPU."""
import argparse
from pilot_trainer import resolve_trainer
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--steps', type=int, default=32, help='Optimizer steps, four examples each')
parser.add_argument('--check', action='store_true', help='Validate data and smoke-test CUDA without training')
mode = parser.add_mutually_exclusive_group()
mode.add_argument('--probe-16k', action='store_true', help='Stress-test 16384 tokens without saving weights')
mode.add_argument('--doors-from', type=Path, help='Continue this adapter for one epoch on hinged doors')
mode.add_argument('--c12-data', action='store_true', help='Build 16K C12 JSON tasks and token tables offline')
mode.add_argument('--c12-from',type=Path,help='Continue an adapter on compact C12 JSON tasks')
parser.add_argument('--c12-steps',type=int,help='Cap compact training updates (default one epoch)')
parser.add_argument('--nf4', action='store_true', help='Quantize the frozen base for the long-context path')
args = parser.parse_args()
if args.c12_steps is not None and (not args.c12_from or args.c12_steps < 1):
    parser.error('--c12-steps needs --c12-from and a positive count')
if args.nf4 and not (args.probe_16k or args.doors_from or args.c12_from):
    parser.error('--nf4 needs --probe-16k, --doors-from or --c12-from')
if (args.check or args.steps != 32) and (args.probe_16k or args.doors_from or args.c12_from or args.c12_data):
    parser.error('--check and --steps apply only to the original pilot')
if args.steps < 1:
    parser.error('--steps must be positive')

home=Path(__file__).resolve().parents[1]
root=home/'exports/catalog'
work=root/'local-q35'
python=work/'env/Scripts/python.exe'
trainer=resolve_trainer(root, home.parent/'khr3')
if not python.exists():
    cuda=home.parent/'CubicWave/.venv-train-cu128'
    subprocess.run(['uv','venv','--python',cuda/'Scripts/python.exe',work/'env'],check=True)
    subprocess.run(['uv','pip','install','--python',python,'transformers==5.27.1','pillow'],check=True)
    (work/'env/Lib/site-packages/cuda.pth').write_text(str(cuda/'Lib/site-packages')+'\n')
env=dict(os.environ,PYTHONUTF8='1',PYTHONUNBUFFERED='1',MAX_LENGTH='2048',
         HF_HOME=str(home.parent/'AI/caches/huggingface'),HF_HUB_OFFLINE='0',
         BASE_MODEL='Qwen/Qwen3.5-2B',BASE_REVISION='15852e8c16360a2fea060d615a32b45270f8a8fc')
env.pop('PYTHONPATH',None)
env.setdefault('TRITON_HOME', str(work))
env.setdefault('TRITON_CACHE_DIR', str(work/'triton-cache'))
env.setdefault('TORCHINDUCTOR_CACHE_DIR', str(work/'inductor-cache'))
if args.probe_16k or args.doors_from or args.c12_from or args.c12_data:
    env.update(HF_HUB_OFFLINE='1',MAX_LENGTH='16384')
    if args.c12_data:
        for script in ['c12_tasks.py','c12_lengths.py']:
            subprocess.run([python,home/'conversion'/script],env=env,check=True)
    else:
        command = [python,home/'conversion/long_q35.py']
        if args.doors_from:
            command.extend(['--doors-from',args.doors_from.resolve(strict=True)])
        if args.c12_from:
            command.extend(['--c12-from',args.c12_from.resolve(strict=True)])
            if args.c12_steps:
                command.extend(['--c12-steps',str(args.c12_steps)])
        if args.nf4:
            command.append('--nf4')
        subprocess.run(command,env=env,check=True)
    sys.exit(0)
smoke = [home/'conversion/smoke_local_q35.py']
train = [home/'conversion/still_q35.py','--data',root/'clean','--steps',str(args.steps)]
if args.check:
    subprocess.run([python,trainer,*train[1:],'--check'],env=env,check=True)
    subprocess.run([python,*smoke],env=env,check=True)
    print('Preflight passed. No training run started.')
    sys.exit(0)
run=work/datetime.now().strftime('%Y%m%d-%H%M%S')
run.mkdir()
print('Training output:',run,'Requested steps:',args.steps,flush=True)
with (run/'training.log').open('w',encoding='utf8') as log:
    for command in [smoke, train]:
        with subprocess.Popen([python,*command],cwd=run,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              encoding='utf8',errors='replace') as process:
            for line in process.stdout:
                log.write(line);log.flush()
                print(line.rstrip().encode(sys.stdout.encoding,'replace').decode(sys.stdout.encoding),flush=True)
        if process.returncode:sys.exit(process.returncode)
import json
adapter=run/'kolmo-adapter'
report=json.loads((adapter/'run.json').read_text())
if report['steps']!=args.steps or not report['examples'].get('vision_python') or not any(adapter.glob('adapter_model.*')):
    raise SystemExit('Incomplete image training. See training.log.')
print('Completed',adapter)
