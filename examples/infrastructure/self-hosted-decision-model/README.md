# Self-hosted decision model

[`decision_model.ipynb`](decision_model.ipynb) turns the open-source [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) into a basic *decision model* that triages user feedback into `bug`, `feature_request`, `question`, or `other`, and returns a probability for each label instead of free text. It builds the model first with HuggingFace Transformers, then serves it with vLLM on the same machine.

## Prerequisites

- A Linux x86_64 machine with an NVIDIA GPU with at least 24 GB of memory, and driver 580 or newer (CUDA 13.0). Tested on a Crusoe L40S (48 GB) VM running Ubuntu 24.04.
- About 30 GB of free disk: 9 GB for the Python environment and 16 GB for the model weights.
- Internet access to GitHub, PyPI, and Hugging Face. Qwen3-8B is public, so no Hugging Face token is needed.

## Set up the environment

The environment is pinned in [`pyproject.toml`](pyproject.toml) and [`uv.lock`](uv.lock) and managed with [uv](https://docs.astral.sh/uv/). On the GPU machine:

```bash
# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.local/bin/env

# Get the example
git clone https://github.com/crusoecloud/crusoe-developer-hub.git
cd crusoe-developer-hub/examples/infrastructure/self-hosted-decision-model

# Install the locked environment and start Jupyter
uv run --managed-python jupyter lab
```

On the first run, `uv run` downloads Python 3.12 if the machine doesn't have it and installs vLLM, PyTorch, Transformers, and Jupyter from `uv.lock`, which takes a few minutes. Later runs start right away.

Open `decision_model.ipynb` and run the cells from the top. The first code cell is a smoke test: it prints the GPU and the vLLM and PyTorch versions, and fails if the kernel can't use CUDA.

### On a remote GPU VM

Jupyter runs on the VM, and you open it in your laptop's browser through an SSH tunnel.

1. On your laptop, connect with port 8888 forwarded. On Crusoe Ubuntu images the user is `ubuntu`.

   ```bash
   ssh -L 8888:localhost:8888 <user>@<vm-ip>
   ```

2. In that SSH session, run the setup commands above, but start Jupyter without a browser:

   ```bash
   uv run --managed-python jupyter lab --no-browser
   ```

3. On your laptop, open the `http://localhost:8888/lab?token=...` link that Jupyter prints, including the token, and open `decision_model.ipynb`.

Keep the SSH session open while you work: closing it stops Jupyter and the tunnel. On later sessions, skip the install and clone: connect with the same `-L` flag, `cd` into the folder, and run the `uv run` command again.

If port 8888 is already in use on your laptop or the VM, pick another port, such as 8899, in both places: `ssh -L 8899:localhost:8899 ...` and `jupyter lab --no-browser --port 8899`.
