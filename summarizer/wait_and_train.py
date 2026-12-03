import os, sys, time, subprocess, re
from datetime import datetime

MIN_FREE_GIB=8.0
MAX_WAIT_SECONDS=2*60*60
POLL_SECONDS=60
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF","expandable_segments:True")
start=time.time()
log=open("training_wait.log","a",buffering=1)
def say(message):
    line=f"[{datetime.now().isoformat(timespec='seconds')}] {message}"
    print(line,file=log,flush=True); print(line,flush=True)

def gpu_memory():
    result=subprocess.run(["nvidia-smi"],capture_output=True,text=True)
    if result.returncode:
        raise RuntimeError(result.stderr or "nvidia-smi failed")
    match=re.search(r"(\d+)MiB\s*/\s*(\d+)MiB",result.stdout)
    if not match:
        raise RuntimeError("Could not parse MIG memory from nvidia-smi.")
    used,total=map(int,match.groups())
    return (total-used)/1024, total/1024

say("Waiting for GPU capacity using nvidia-smi (without reserving a CUDA context).")
while time.time()-start < MAX_WAIT_SECONDS:
    free_gib,total_gib=gpu_memory()
    say(f"GPU memory free: {free_gib:.2f} / {total_gib:.2f} GiB.")
    if free_gib >= MIN_FREE_GIB:
        say("GPU capacity available. Starting fine-tuning.")
        result=subprocess.run([sys.executable,"train.py"],env=os.environ.copy())
        say(f"Training process exited with code {result.returncode}.")
        raise SystemExit(result.returncode)
    time.sleep(POLL_SECONDS)
say("Timed out after 2 hours waiting for GPU memory. No training was started.")
raise SystemExit(3)
