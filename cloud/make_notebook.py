"""Generates cloud/forgeai_gpu_server.ipynb (kept as code so it is diffable).

Run:  python cloud/make_notebook.py
"""

import json
from pathlib import Path

MODELS = ["qwen2.5:7b-instruct", "llama3.1:8b", "nomic-embed-text"]

cells = [
    ("markdown", """# ForgeAI GPU server (Kaggle / Colab)

Runs **Ollama on a free cloud GPU** and exposes it through a temporary Cloudflare tunnel, so `forge` on your laptop can use it.

**Before running:**
- **Kaggle:** Settings → Accelerator → *GPU T4 x2*; Settings → *Internet on* (needs a phone-verified account).
- **Colab:** Runtime → Change runtime type → *T4 GPU*.

Then **Run all**. Cell 4 prints a `https://….trycloudflare.com` URL. On your laptop (PowerShell):

```powershell
$env:FORGE_OLLAMA_URL = "https://<printed-url>"
forge doctor
```

Keep this tab open: the last cell keeps the session alive and reports health. The URL is unguessable but public while it runs and Ollama has no auth, so don't share it, and stop the notebook when you are done."""),
    ("code", """# 1. Check the GPU and internet (stops here with a clear message if either is missing)
import os, shutil, subprocess, sys, time, urllib.request
gpu =subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader",
                     shell=True, capture_output=True, text=True)
if gpu.returncode != 0:
    raise RuntimeError("NO GPU. Kaggle: Settings -> Accelerator -> GPU T4 x2 (or P100). "
                       "Colab: Runtime -> Change runtime type -> T4 GPU. Then rerun all.")
print("GPU:", gpu.stdout.strip())
try:
    urllib.request.urlopen("https://ollama.com", timeout=15)
    print("internet: ok")
except Exception as e:
    raise RuntimeError(f"NO INTERNET ({e}). Kaggle: Settings -> Internet -> On "
                       "(needs a phone-verified account). Then rerun all.")"""),
    ("code", """# 2. Install Ollama + cloudflared (shows errors instead of hiding them)
def sh(cmd):
    r = subprocess.run(["bash", "-o", "pipefail", "-c", cmd], capture_output=True, text=True)
    if r.returncode != 0:
        print(f"FAILED ({r.returncode}): {cmd}\\n{r.stdout[-1500:]}\\n{r.stderr[-1500:]}")
    return r.returncode == 0

ARCHIVE = "https://ollama.com/download/ollama-linux-amd64.tar.zst"  # bin/ollama + lib/ollama (CUDA libs)

def unpack_with_python():
    # No zstd binary: decompress in Python, so a broken apt mirror cannot block the install.
    sh(f"{sys.executable} -m pip install -q zstandard")
    import tarfile, zstandard
    with urllib.request.urlopen(ARCHIVE, timeout=600) as resp, \\
         zstandard.ZstdDecompressor().stream_reader(resp) as reader, \\
         tarfile.open(fileobj=reader, mode="r|") as tar:
        # official Ollama release archive; `filter` exists only on newer Pythons
        tar.extractall("/usr/local", **({"filter": "fully_trusted"} if hasattr(tarfile, "fully_trusted_filter") else {}))
    return True

if not shutil.which("ollama"):
    # `apt-get update` can fail on Kaggle because of unrelated third-party repos (e.g. a CRAN
    # mirror mid-sync), so don't chain the install to it.
    if not shutil.which("zstd") and not sh("apt-get -qq install -y zstd"):
        sh("apt-get -qq update || true"); sh("apt-get -qq install -y zstd")
    print("downloading Ollama (~1.5 GB) ...", flush=True)
    if shutil.which("zstd"):
        sh(f"curl -fsSL {ARCHIVE} | tar --zstd -x -C /usr/local") or unpack_with_python()
    else:
        unpack_with_python()
OLLAMA =shutil.which("ollama") or ("/usr/local/bin/ollama" if os.path.exists("/usr/local/bin/ollama") else None)
if not OLLAMA:
    raise RuntimeError("Ollama did not install - see the FAILED lines above.")

if not shutil.which("cloudflared"):
    sh("curl -fsSL -o /usr/local/bin/cloudflared "
       "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 "
       "&& chmod +x /usr/local/bin/cloudflared")
CLOUDFLARED = shutil.which("cloudflared") or "/usr/local/bin/cloudflared"
if not os.path.exists(CLOUDFLARED):
    raise RuntimeError("cloudflared did not install - see the FAILED lines above.")
print(subprocess.run([OLLAMA, "--version"], capture_output=True, text=True).stdout.strip())
print(subprocess.run([CLOUDFLARED, "--version"], capture_output=True, text=True).stdout.strip())"""),
    ("code", f"""# 3. Start Ollama (all models stay loaded: ~12 GB fits a 16 GB T4) and pull models
env = dict(os.environ, OLLAMA_HOST="0.0.0.0:11434", OLLAMA_KEEP_ALIVE="-1",
           OLLAMA_MAX_LOADED_MODELS="3", OLLAMA_NUM_PARALLEL="1")
ollama = subprocess.Popen([OLLAMA, "serve"], env=env, stdout=open("ollama.log", "w"), stderr=subprocess.STDOUT)
for _ in range(60):
    try:
        urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2); break
    except Exception:
        time.sleep(1)
else:
    raise RuntimeError("ollama serve did not start:\\n" + open("ollama.log").read()[-2000:])
for m in {MODELS!r}:
    print("pulling", m, flush=True); subprocess.run([OLLAMA, "pull", m], check=True, stdout=subprocess.DEVNULL)
print(subprocess.run([OLLAMA, "list"], capture_output=True, text=True).stdout)"""),
    ("code", """# 4. Open the tunnel and print the URL
import re
tunnel = subprocess.Popen([CLOUDFLARED, "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:11434",
                           "--http-host-header", "localhost:11434"],
                          stdout=open("tunnel.log", "w"), stderr=subprocess.STDOUT)
url = None
for _ in range(60):
    m = re.search(r"https://[a-z0-9-]+\\.trycloudflare\\.com", open("tunnel.log").read())
    if m:
        url = m.group(0); break
    time.sleep(1)
print("\\n" + "=" * 70)
print(f'$env:FORGE_OLLAMA_URL = "{url}"' if url else "tunnel failed - see tunnel.log")
print("=" * 70)"""),
    ("code", f"""# 5. Warm up: load every model onto the GPU once (first call is slow, later calls are fast)
import json as _json
def post(path, body):
    req = urllib.request.Request("http://127.0.0.1:11434" + path, _json.dumps(body).encode(),
                                 {{"Content-Type": "application/json"}})
    return _json.load(urllib.request.urlopen(req, timeout=600))
for m in {MODELS[:2]!r}:
    t = time.time(); post("/api/chat", {{"model": m, "messages": [{{"role": "user", "content": "Say OK"}}],
                                        "stream": False, "options": {{"num_ctx": 8192}}}})
    print(f"{{m}} ready in {{time.time() - t:.1f}}s")
post("/api/embed", {{"model": "{MODELS[2]}", "input": ["warm up"]}}); print("embeddings ready")
print(subprocess.run([OLLAMA, "ps"], capture_output=True, text=True).stdout)"""),
    ("code", """# 6. Keep-alive + health (leave running while you use forge; interrupt to stop)
try:
    while True:
        ok = ollama.poll() is None and tunnel.poll() is None
        try:
            urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=5)
        except Exception:
            ok = False
        print(time.strftime("%H:%M:%S"), "healthy" if ok else "PROBLEM - check ollama.log / tunnel.log", url, flush=True)
        time.sleep(60)
except KeyboardInterrupt:
    tunnel.terminate(); ollama.terminate(); print("stopped")"""),
]


def to_cell(kind: str, src: str) -> dict:
    cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    return cell


nb = {
    "cells": [to_cell(k, s) for k, s in cells],
    "metadata": {
        "accelerator": "GPU",
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
out = Path(__file__).with_name("forgeai_gpu_server.ipynb")
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"wrote {out}")
