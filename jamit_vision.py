from pathlib import Path
import subprocess
def caption(image):
    ai=Path(__file__).resolve().parents[1]/'AI'
    cmd=[ai/'llama-b13054-cuda12.4/llama-mtmd-cli.exe','-m',ai/'gguf/sand3d-v7-qwen4-sft-only-Q4_K_M.gguf','--mmproj',ai/'gguf/mmproj-Qwen4-35B-A3B-f16.gguf','--image',image,'-ngl','8','-c','4096','-n','16','--temp','0','--chat-template','chatml','--grammar','root ::= [a-zA-Z]+ (" " [a-zA-Z]+){0,5}', '-p','Identify the main object. Return just an English noun phrase of at most six words. No code.']
    p=subprocess.run(cmd,stdin=subprocess.DEVNULL,capture_output=True,timeout=180)
    if p.returncode: raise RuntimeError(p.stderr.decode(errors='replace')[-600:])
    label=p.stdout.decode(errors='replace').strip()
    if '<think>' in label or not label: raise ValueError('Vision model did not produce a label')
    return label
if __name__=='__main__':
    print(caption('../CubicWave/renders/wishlist_run/previews/barstool_saddle_leather.png'))
