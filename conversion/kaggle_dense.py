"""Prepare a private GPU notebook and score its private Hub predictions locally."""
import argparse
import json
import subprocess
import time
from pathlib import Path
from dense_c12 import REPO, check_revision
from paired_c12 import OUT, ROOT, cases, save

HERE = Path(__file__).resolve().parent
JOB = ROOT/"kaggle-c12-dense"
KERNEL = "pifreak/jamit-c12-pentacoder-9b"
GPU = "NvidiaTeslaT4"

START = """
import time, subprocess, sys, torch
start = time.monotonic()
if not torch.cuda.is_available():
    raise RuntimeError(f"Kaggle GPU missing. torch={torch.__version__} cuda={torch.version.cuda}")
print(torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory, torch.ones(1,device="cuda").item())
subprocess.run([sys.executable,"-m","pip","install","-q","transformers==5.27.1",
                "peft==0.22.0","accelerate==1.16.0","bitsandbytes==0.50.2"],check=True)
"""


def package(directory):
    directory.mkdir(parents=True,exist_ok=True)
    sources = [START, (HERE/"chunk_loss.py").read_text(), (HERE/"dense_c12.py").read_text(), "run(start)"]
    for src in sources:
        compile(src,"cell","exec")
    nb = dict(nbformat=4, nbformat_minor=4,
              metadata=dict(accelerator="GPU",kaggle=dict(isGpuEnabled=True,isInternetEnabled=True,
                            language="python",sourceType="notebook"),
                            kernelspec=dict(name="python3",language="python",display_name="Python 3")),
              cells=[dict(cell_type="code",metadata={},execution_count=None,outputs=[],
                          source=s.splitlines(True)) for s in sources])
    save(directory/"dense.ipynb",nb)
    save(directory/"kernel-metadata.json",dict(id=KERNEL,title="Jamit C12 PentaCoder 9B",
         code_file="dense.ipynb",language="python",kernel_type="notebook",is_private=True,
         enable_gpu=True, machine_shape=GPU, enable_internet=True,
         dataset_sources=[],kernel_sources=[],competition_sources=[]))
    if {p.name for p in directory.iterdir()} != {"dense.ipynb","kernel-metadata.json"}:
        raise ValueError("Unexpected staging files")
    print("Private notebook ready",directory,flush=True)


def cli(*args):
    p = subprocess.run(["kaggle","kernels",*args],capture_output=True,text=True)
    text = (p.stdout+p.stderr).strip()
    print(text,flush=True)
    if p.returncode or "push error" in text.lower():
        raise SystemExit(1)
    return text


def collect():
    from huggingface_hub import HfApi, snapshot_download
    from score_c12 import score
    info = HfApi().model_info(REPO)
    rev = check_revision(info)
    folder = Path(snapshot_download(REPO,revision=rev,allow_patterns=["dense/*.json","run.json"]))
    state = json.loads((folder/"run.json").read_bytes())
    print("Private HF revision",rev,"update",state["step"],"rows",state["rows"])
    if not state["complete"]:
        print("Relaunch to resume")
        return
    data = cases()
    (OUT/"dense").mkdir(parents=True,exist_ok=True)
    for name,(request,_) in data.items():
        path = folder/"dense"/(name+".json")
        if path.exists():
            sample = json.loads(path.read_bytes())
            if sample["request"] != request:
                raise ValueError("Validation prompt mismatch")
            save(OUT/"dense"/path.name,sample)
    score(data,OUT)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["prepare","launch","collect"],default="launch",nargs="?")
    mode = p.parse_args().mode
    if mode == "collect":
        collect()
        return
    path = JOB/"kernel"
    package(path)
    if mode == "prepare":
        return
    marker = JOB/"secret-attached"
    if not marker.exists():
        cli("push","-p",path,"--no-run")
        print("https://www.kaggle.com/code/"+KERNEL+"/edit")
        input("Attach HF_TOKEN in Add-ons > Secrets (dataset read and private model write). Press Enter once attached. ")
        marker.touch()
    else:
        status = cli("status",KERNEL).upper()
        if "RUNNING" in status or "QUEUED" in status:
            raise SystemExit("Already submitted")
        from huggingface_hub import HfApi
        api = HfApi()
        if api.repo_exists(REPO):
            info = api.model_info(REPO)
            check_revision(info)
            if sum(f.rfilename.startswith("dense/") and f.rfilename.endswith(".json") for f in info.siblings)==212:
                collect()
                return
    result = cli("push","-p",path,"--timeout","43200","--accelerator",GPU)
    if "successfully pushed" not in result.lower():
        raise SystemExit("Check the Kaggle notebook before resubmitting")
    while True:
        time.sleep(60)
        status = cli("status",KERNEL).upper()
        if "COMPLETE" in status:
            collect()
            return
        if not any(x in status for x in ["RUNNING","QUEUED","INITIALIZING","STARTING"]):
            raise SystemExit("Check the execution log at https://www.kaggle.com/code/"+KERNEL)


if __name__ == "__main__":
    main()
