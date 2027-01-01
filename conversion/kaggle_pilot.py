"""Submit the private pifreak CAD pilot. Rerun to resume monitoring."""
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1] / 'exports/catalog'
ARCHIVE = ROOT / 'clean/clean-kaggle-pr5-e1c6a69.zip'
SHA = 'ead5c214aa529b3055b3f15fa8fe06314cbec26fa9d99e1aae187194316128b8'
JOB = ROOT / 'kaggle-e1c6a69'
DATA = JOB / 'data'
CODE = JOB / 'kernel'
DS = 'pifreak/kolmo-image-cad-e1c6a69'
KERNEL = 'pifreak/kolmo-image-cad-pilot-e1c6a69'


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2), encoding='utf8')


def stage():
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != SHA:
        raise ValueError('Archive fingerprint mismatch')
    for d in (DATA, CODE):
        d.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(ARCHIVE) as z:
        if z.testzip() is not None:
            raise ValueError('Invalid training ZIP')
        book = json.loads(z.read('ImageCAD.ipynb'))
    # Preserve the ZIP byte-for-byte across Kaggle ingestion.
    shutil.copyfile(ARCHIVE, DATA / 'catalog.bin')
    write(DATA / 'dataset-metadata.json', dict(title='Kolmo Image CAD e1c6a69', id=DS,
          licenses=[dict(name='other')]))
    if {p.name for p in DATA.iterdir()} != {'catalog.bin','dataset-metadata.json'}:
        raise ValueError('Unexpected file in private upload directory')
    book['cells'][0]['source'] = ['# Kolmo Image CAD private pilot (32 optimizer steps)']
    book['metadata']['accelerator'] = 'GPU'
    book['metadata']['kaggle'] = dict(isGpuEnabled=True, isInternetEnabled=True,
                                      language='python', sourceType='notebook')
    # Run before pip. A failed allocation must be distinguishable from a broken torch build.
    probe = """import os, shutil, subprocess
import torch
smi = shutil.which('nvidia-smi')
gpu = subprocess.run([smi, '-L'], capture_output=True, text=True) if smi else None
print('nvidia-smi:', (gpu.stdout or gpu.stderr) if gpu else 'not installed', flush=True)
print('CUDA_VISIBLE_DEVICES:', os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>'),
      'torch:', torch.__version__, 'CUDA build:', torch.version.cuda,
      'device count:', torch.cuda.device_count(), flush=True)
if not torch.cuda.is_available():
    if gpu and 'GPU 0:' in gpu.stdout:
        if not torch.version.cuda:
            raise RuntimeError('GPU visible but the installed torch build is CPU-only')
        torch.cuda.init()
    raise RuntimeError('CUDA unavailable at notebook startup. Check Kaggle accelerator settings and GPU quota.')
print('CUDA tensor check:', torch.ones(1,device='cuda').item(), torch.cuda.get_device_name(), flush=True)
"""
    compile(probe,'gpu-check','exec')
    book['cells'].insert(1,dict(cell_type='code',metadata={},outputs=[],execution_count=None,
                                source=probe.splitlines(True)))
    book['cells'][-1]['source'] = (f"""import hashlib, json, os, runpy, sys, zipfile
from pathlib import Path
import torch
assert torch.cuda.is_available(), 'CUDA lost after package installation'
print(torch.cuda.get_device_name())
archive, = Path('/kaggle/input').rglob('catalog.bin')
assert hashlib.sha256(archive.read_bytes()).hexdigest() == '{SHA}'
root = Path('/kaggle/temp/kolmo')
with zipfile.ZipFile(archive) as z:
    z.extractall(root)
os.chdir('/kaggle/working')
os.environ['MAX_LENGTH'] = '3072'
script = str(root / 'train_kolmo.py')
sys.argv = [script, '--data', str(root), '--steps', '32']
runpy.run_path(script, run_name='__main__')
report = json.loads(Path('kolmo-adapter/run.json').read_text())
assert report['steps'] == 32 and report['examples'].get('vision_python',0) > 0, report
""").splitlines(True)
    compile(''.join(book['cells'][-1]['source']), 'pilot', 'exec')
    write(CODE / 'pilot.ipynb', book)
    write(CODE / 'kernel-metadata.json', dict(id=KERNEL,title='Kolmo Image CAD Pilot e1c6a69',
          code_file='pilot.ipynb',language='python',kernel_type='notebook',is_private=True,
          enable_gpu=True,enable_internet=True,dataset_sources=[DS],competition_sources=[],kernel_sources=[]))
    print('Verified private staging at', JOB, flush=True)


def cli(*args):
    p = subprocess.run(['kaggle', *args], capture_output=True, text=True, encoding='utf8', errors='replace',
                       env=dict(os.environ, PYTHONIOENCODING='utf-8'))
    result = (p.stdout + '\n' + p.stderr).strip()
    if p.returncode or 'kernel push error' in result.lower() or 'invalid dataset sources' in result.lower():
        raise SystemExit(result or 'Kaggle command failed')
    return p.stdout.strip() or result


def wait_for_input():
    """Confirm the uploaded file directly. GetDatasetStatus can reject private datasets."""
    for attempt in range(30):
        try:
            listing = cli('datasets','files',DS,'--csv')
        except SystemExit as exc:
            if not any(code in str(exc) for code in ('403 Client Error','404 Client Error')):
                raise
            if attempt >= 2:
                print('File listing unavailable. Checking ownership in the private account list.', flush=True)
                owned = cli('datasets','list','--mine','--search',DS.split('/')[1],'--csv')
                if any(DS in row for row in csv.reader(owned.splitlines())):
                    print('Found the dataset. The notebook will verify the mounted archive hash.', flush=True)
                    return
                raise
        else:
            if any('catalog.bin' in row for row in csv.reader(listing.splitlines())):
                print('Kaggle lists catalog.bin in '+DS, flush=True)
                return
        print('Waiting for Kaggle to index the upload...',flush=True)
        time.sleep(10)
    raise SystemExit('catalog.bin is not visible yet. Rerun to resume without uploading again.')


def save_log():
    marker = JOB/'submitted'
    match = re.search(r'Kernel version (\d+)', marker.read_text(encoding='utf8')) if marker.exists() else None
    version = match.group(1) if match else None
    target = KERNEL + ('/'+version if version else '')
    log = cli('kernels','logs',target)
    if not log.strip():
        raise SystemExit('Execution log is still empty. Retry --logs in a minute.')
    path = JOB / ('pilot-v'+(version or 'latest')+'.log')
    path.write_text(log, encoding='utf8')
    try:
        events = json.loads(log)
        log = ''.join(event['data'] for event in events)
    except (ValueError, KeyError, TypeError):
        pass
    print('Saved',path,flush=True)
    print('\n'.join(log.splitlines()[-45:])[-5000:])


def run(retry=False):
    creds = Path(os.environ.get('KAGGLE_CONFIG_DIR',Path.home()/'.kaggle')) / 'credentials.json'
    if json.loads(creds.read_text())['username'].lower() != 'pifreak':
        raise SystemExit('Expected pifreak OAuth account')
    created = JOB/'uploaded'
    pushed = JOB/'submitted'
    if retry:
        if not (created.exists() and pushed.exists()):
            raise SystemExit('Missing previous submission record.')
        status = cli('kernels','status',KERNEL).splitlines()[0].lower()
        if not any(state in status for state in ('status.error','status.failed','status.cancelled')):
            raise SystemExit('Retry refused because the latest run is not confirmed failed.')
    if not created.exists():
        print(cli('datasets','create','-p',DATA,'--keep-tabular'),flush=True)
        created.touch()
    if retry or not pushed.exists():
        wait_for_input()
        print('Requesting NvidiaTeslaT4 on Kaggle for the private pilot...',flush=True)
        result = cli('kernels','push','-p',CODE,'--timeout','7200','--accelerator','NvidiaTeslaT4')
        print(result,flush=True)
        if 'successfully pushed' not in result.lower():
            raise SystemExit('Unexpected Kaggle push response. Check the notebook before retrying.')
        pushed.write_text(result,encoding='utf8')
    print('https://www.kaggle.com/code/'+KERNEL,flush=True)
    while True:
        status = cli('kernels','status',KERNEL)
        print(status,flush=True)
        if 'complete' in status.lower().splitlines()[0]:
            break
        if any(s in status.lower() for s in ['error','cancel','fail','timeout']):
            save_log()
            raise SystemExit('Run stopped. No new version submitted automatically.')
        time.sleep(45)
    out = JOB/'output'
    out.mkdir(exist_ok=True)
    print(cli('kernels','output',KERNEL,'-p',out))
    report, = out.rglob('run.json')
    data = json.loads(report.read_text())
    if data['steps'] != 32 or not data['examples'].get('vision_python') or not any(report.parent.glob('adapter_model.*')):
        raise SystemExit('Incomplete multimodal adapter')
    print(report, data)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--logs', action='store_true')
    modes.add_argument('--stage-only', action='store_true')
    modes.add_argument('--retry-failed', action='store_true')
    args = parser.parse_args()
    if args.logs:
        save_log()
    else:
        stage()
        if not args.stage_only:
            run(args.retry_failed)
