# Hosting ForgeAI

The hosted app is the ForgeAI web UI in **read-only mode**, serving the two committed demo runs. Visitors can:
- browse every artifact: requirements, the groundability guard, tool decisions, the generated eval cases with the agent's answers and the grader's notes, the optimizer's kept and reverted changes, the honest report, and the regression reports
- **chat** with the produced agents, while a model server is online

Builds and regression checks are switched off in the hosted app. They start GPU jobs and write files, so they run on a local install (`forge ui`).

**Why the models aren't hosted too.** Free tiers have no GPU. A 7B model on 2 shared CPUs takes minutes per answer, and Render's free tier has 512 MB of RAM. So the app talks to an external Ollama server through `FORGE_OLLAMA_URL`, normally the Kaggle T4 notebook in [`cloud/`](cloud/README.md). While no model server is running, the page says "model server offline", and everything except chat still works.

## What is in the repository for this

| File | Purpose |
|---|---|
| `Dockerfile` | Python 3.11 slim image. It installs `forgeai[ui]`, copies `runs/` and `demos/`, runs as uid 1000, and serves `forge ui --read-only` on `$PORT` (default 7860) |
| `.dockerignore` | Keeps `.venv`, the model cache, scratch runs and tests out of the image |
| `render.yaml` | Render blueprint: free Docker web service, with `FORGE_OLLAMA_URL` as a secret |
| `hosting/huggingface/README.md` | Hugging Face Space card (front matter: `sdk: docker`, `app_port: 7860`) |
| `hosting/prepare_hf_space.ps1` | Builds a folder ready to push to a Space |

What read-only mode does (`forge ui --read-only`, or `FORGE_READ_ONLY=1`; binding to anything other than localhost forces it on):
- builds and regression checks return 403, and their buttons are hidden
- scratch runs are not listed
- chat answers one question at a time, at most 20 per minute across all visitors, 500 characters per question
- error messages never include the model server's address

---

## Option A: Render (recommended; deploys straight from GitHub)

1. Sign in at <https://render.com> with your GitHub account. The free plan needs no card.
2. **New → Blueprint**, pick the `squidchemistry/ForgeAI` repository, and click **Apply**. Render reads `render.yaml`.
3. When asked for `FORGE_OLLAMA_URL`, paste the current Kaggle tunnel address, or leave it empty for now. Chat will then show as offline.
4. Wait for the first deploy, about 5 minutes. Your URL looks like `https://forgeai-xxxx.onrender.com`.
5. Check it: open the URL, and the **Runs** page should show `hr` and `procurement`. The status pill shows either "models ready" or "model server offline".

Every push to `main` redeploys automatically.

Free-tier behaviour: the service sleeps after 15 minutes without visitors, and the next visit takes about a minute to wake it. Open the page a minute before you present.

## Option B: Hugging Face Spaces

You'll need [Git LFS](https://git-lfs.com) installed (`git lfs version`), because Spaces reject plain binary files such as the demo PDFs.

1. At <https://huggingface.co/new-space>, set the name to `forgeai`, the SDK to **Docker → Blank**, the hardware to **CPU basic (free)**, and visibility to **Public**. Click **Create Space**.
2. Under **Settings → Access Tokens**, create a token with **write** access.
3. From the repository root, build the Space folder and push it:

```powershell
powershell -File hosting\prepare_hf_space.ps1 -Out ..\forgeai-space
cd ..\forgeai-space
git init -b main
git lfs install
git lfs track "*.pdf"
git add .gitattributes .
git commit -m "ForgeAI read-only demo"
git remote add space https://huggingface.co/spaces/<your-username>/forgeai
git push --force space main
```

When Git asks for credentials, the user is your Hugging Face username and the password is the token.

4. In the Space, go to **Settings → Variables and secrets → New secret**. Set the name to `FORGE_OLLAMA_URL` and the value to the tunnel address.
5. The Space builds by itself, in about 5 minutes. It lives at `https://huggingface.co/spaces/<your-username>/forgeai`.

To update the Space later, re-run step 3 from a fresh `prepare_hf_space.ps1` folder.

## Option C: any machine with Docker

```powershell
docker build -t forgeai-demo .
docker run --rm -p 7860:7860 -e FORGE_OLLAMA_URL=<model server URL> forgeai-demo
```

Then open http://localhost:7860.

---

## Turning chat on for a demo

1. Start the Kaggle notebook (see [`cloud/README.md`](cloud/README.md)) and copy the `https://….trycloudflare.com` address it prints.
2. Set it as `FORGE_OLLAMA_URL` on the host:
   - **Render:** service → **Environment** → edit → **Save**. Render restarts the service.
   - **Hugging Face:** **Settings → Variables and secrets** → edit the secret. The Space restarts.
3. Reload the page. The status pill should say "models ready".

The tunnel address changes every time the notebook restarts, so repeat step 2 each time.

**Security.** The tunnel itself is unauthenticated: anyone who learns its address can use that GPU. The hosted app keeps it in a secret and never shows it. Don't paste it anywhere public, and stop the Kaggle notebook when the demo is over. Kaggle also ends sessions after about 12 hours and limits weekly GPU time.

## Troubleshooting

| Symptom | Fix |
|---|---|
| "model server offline" | The notebook isn't running, or the secret holds an old tunnel address. Restart the notebook and update the secret |
| Hugging Face push rejected: "binary files" | Git LFS isn't set up: run `git lfs install`, then `git lfs track "*.pdf"`, then commit again |
| Render deploy fails on memory | Uncommon for this image. Check the build log, or use the Hugging Face option, which gives 16 GB |
| Chat says "another visitor's question is being answered" | Working as designed: the public demo answers one question at a time |
