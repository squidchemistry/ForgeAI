# Running ForgeAI against a free cloud GPU

The laptop has no usable GPU: Ollama can't use an Intel Iris Xe, so a 7B model on the CPU takes about 40 seconds per call and a full factory run takes 2–3 hours. The fix is to run Ollama on a free Kaggle or Colab T4 and point `forge` at it through a temporary Cloudflare tunnel. The `forge` code runs unchanged; only the URL differs.

## Steps

1. Upload [`forgeai_gpu_server.ipynb`](forgeai_gpu_server.ipynb) to **Kaggle** (Create → New Notebook → File → Import) or **Colab** (File → Upload notebook).
2. Turn on the GPU:
   - **Kaggle:** Settings → Accelerator → GPU T4 x2, and Settings → Internet on. Internet access needs a phone-verified account.
   - **Colab:** Runtime → Change runtime type → T4 GPU.
3. **Run all.** Pulling the models takes about 3–5 minutes. Cell 4 prints a line like:
   ```
   $env:FORGE_OLLAMA_URL = "https://something-random.trycloudflare.com"
   ```
4. On the laptop, in the project folder, paste that line and then run:
   ```powershell
   forge doctor
   forge build demos\hr\brief.txt demos\hr\docs --out runs\hr --auto
   ```
5. Leave the notebook tab open. Its last cell keeps the session alive. Interrupt that cell when you're done.

## Notes

- **The URL changes every session.** If the notebook restarts, copy the new URL.
- **Cache:** LLM responses are cached in `.forge_cache/` on the laptop, keyed by the full request, so re-runs skip calls that were already made.
- **Timeouts:** Cloudflare cuts requests that take longer than 100 seconds. T4 calls take seconds, and the client retries brief tunnel errors (502/524).
- **Colab caveat:** Colab's free tier restricts web services unrelated to interactive use. A tunnel that serves an API is a grey area: it usually works, but Colab may warn or disconnect. If that happens, use Kaggle, which runs the same notebook.
- **Privacy:** the tunnel URL is public while it runs, and Ollama has no authentication. Use it only with the synthetic demo documents, and don't share the URL.
- **Fallback with no cloud:** use the 3B CPU profile. It's about 2.5× faster than 7B on the CPU, but lower quality.
  ```powershell
  $env:FORGE_CONFIG = "forgeai.cpu.yaml"; Remove-Item Env:FORGE_OLLAMA_URL -ErrorAction SilentlyContinue
  ```
- **Rebuilding the notebook:** it's generated from [`make_notebook.py`](make_notebook.py). Edit that file and run `python cloud/make_notebook.py`.
