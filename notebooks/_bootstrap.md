# Notebook bootstrap cell

Every notebook in this folder starts with the cell below, **copied verbatim**. It runs on the
(remote) Colab VM and makes the `mrz` package importable there:

1. clones the private repo (or `git pull`s it if already cloned in this VM session),
2. `pip install -e ".[train]"` (torch is already on Colab and is not reinstalled),
3. puts `src/` on `sys.path` (an editable install in a live kernel is otherwise only visible
   after a restart),
4. enables `autoreload`, so re-running the cell after a `git push` picks up code changes without
   restarting the kernel.

## One-time setup

1. Create a **fine-grained GitHub token** at <https://github.com/settings/personal-access-tokens/new>:
   - Resource owner: `pablo-escobar-ops`. Repository access: *Only select repositories* →
     `mrz-research`.
   - Permissions: *Contents: Read-only*. That's all it needs.
   - An expiry of e.g. 90 days.
2. Make it available to the VM. The bootstrap tries these in order:
   1. the env var `GITHUB_TOKEN`,
   2. the file `MyDrive/mrz/secrets/github_token` (works once Drive is mounted; recommended for
      VS Code),
   3. the Colab secret `GITHUB_TOKEN` (works in the Colab web UI; reportedly not via VS Code),
   4. a password prompt.

The token is sent as an HTTP header and is **not** written into `.git/config` on the VM.

## Per-session steps when using VS Code + the Colab extension

1. Select a Colab kernel (T4 GPU).
2. Run the command **"Colab: Mount Google Drive to Server..."** and execute the cell it inserts.
   Inside VS Code, `drive.mount()` called from our code may not complete its auth flow.
3. Run the bootstrap cell.

## The cell

```python
# --- mrz bootstrap: keep identical across notebooks (source: notebooks/_bootstrap.md) ---
REPO_URL = "https://github.com/pablo-escobar-ops/mrz-research.git"
BRANCH = "main"
REPO_DIR = "/content/mrz-research"
TOKEN_FILE = "/content/drive/MyDrive/mrz/secrets/github_token"

import base64, getpass, os, subprocess, sys

def _github_token():
    if os.environ.get("GITHUB_TOKEN"):
        return os.environ["GITHUB_TOKEN"]
    if os.path.isfile(TOKEN_FILE):
        with open(TOKEN_FILE) as fh:
            return fh.read().strip()
    try:
        from google.colab import userdata
        return userdata.get("GITHUB_TOKEN")
    except Exception:
        return getpass.getpass("GitHub token (read-only, mrz-research): ").strip()

def _git(*args):
    os.environ["GITHUB_TOKEN"] = token = _github_token()
    basic = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    subprocess.run(["git", "-c", f"http.extraHeader=Authorization: Basic {basic}", *args], check=True)

if os.path.isdir(f"{REPO_DIR}/.git"):
    _git("-C", REPO_DIR, "pull", "--ff-only")
else:
    _git("clone", "--branch", BRANCH, REPO_URL, REPO_DIR)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", f"{REPO_DIR}[train]"], check=True)
if f"{REPO_DIR}/src" not in sys.path:
    sys.path.insert(0, f"{REPO_DIR}/src")
subprocess.run(["git", "-C", REPO_DIR, "log", "-1", "--oneline"], check=True)

%load_ext autoreload
%autoreload 2
```

After the bootstrap, a notebook only does:

```python
from mrz import colab
paths = colab.resolve_paths()        # uses mounted Drive, creates data/runs dirs, sets MRZ_* env vars
# ... load a config from configs/ and call mrz.<module> functions ...
```
