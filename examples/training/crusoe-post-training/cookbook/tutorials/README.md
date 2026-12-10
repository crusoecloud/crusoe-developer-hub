# Tutorials

A guided introduction to Crusoe Managed Post-Training, from a first sample to a GRPO loop you write yourself.
These are Jupyter notebooks, and nothing in them needs a local GPU.

## Running them

Run them from this directory: the requirements and the data script are referenced by
relative path.

```bash
cd tutorials
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt     # the crusoe-post-training SDK plus pinned dependencies
pip install -e ..                   # this cookbook; notebook 05 imports it
python -m ipykernel install --user --name crusoe-post-training --display-name "Crusoe Managed Post-Training"
export CRUSOE_API_KEY=<your key>    # or leave it unset and the notebook prompts for it
jupyter lab
```

You need an Intelligence API key from the [Crusoe Console](https://console.crusoecloud.com/),
and Python 3.12 or 3.13. The first cell of each notebook also runs
`pip install -r requirements.txt` into whichever kernel it is in, so a plain kernel works too.
In VS Code, if that cell cannot find the requirements, set *Jupyter: Notebook File Root* to
`${fileDirname}`.

## The notebooks

![The five notebooks, in the order to read them](assets/notes-notebook-map.svg)

| # | Notebook | What you'll learn | Model |
|---|---|---|---|
| 01 | [Hello World](01_hello_crusoe_post_training.ipynb) | Sessions and the client hierarchy, waiting out provisioning, sampling, chat templates | `Qwen3.8-27B` |
| 02 | [SFT](02_sft_banking77.ipynb) | Supervised fine-tuning on Banking77: loss masking, `forward_backward` / `optim_step`, publishing an adapter | `Qwen3.5-9B` |
| 03 | [GSM8K](03_grpo_gsm8k.ipynb) | GRPO from a verifiable reward: group-relative advantages, sampling a fresh adapter every step | `Qwen3.5-9B-Base` |
| 04 | [Sampling a checkpoint](04_sample_checkpoint.ipynb) | Listing saved checkpoints and serving one next to its base model | `Qwen3.5-9B` |
| 05 | [GSM8K with the cookbook](05_grpo_gsm8k_cookbook.ipynb) | The GRPO loop again, with the corpus, prompt rendering and reward imported from `crusoe.post_training_cookbook` | `Qwen3.5-9B-Base` |

01 to 04 are self-contained: each brings its own helpers. 05 writes out **the algorithm** by
hand (the sampling loop, the advantages, the datums) and imports everything else from the
cookbook, the same corpus, prompt and reward a packaged recipe uses. That makes its numbers
directly comparable with a recipe run
(`python -m crusoe.post_training_cookbook.training --list-recipes`).

Hyperparameters in the notebooks are chosen to finish in one sitting. When the number
matters, run the packaged recipe for that pairing instead.

Every notebook explains itself as it goes: what each cell does, what you should see, and a
diagram wherever a picture is clearer than prose (the token layouts, the GRPO loop, the
session lifecycle). The diagrams are plain SVG files in [`assets/`](assets/), so they render
on GitHub, in JupyterLab and in VS Code alike.

## The data

`prepare_data.py` builds notebooks 02 and 03's data from the public upstream datasets, each
pinned to a commit and checked against a recorded md5, so a moved upstream fails loudly instead
of quietly changing a score. The notebooks run it for you; files already in `data/` are never
overwritten, so to train on your own data, point `DATA` in a notebook's data cell at a
directory of your own files in the same shape.

```bash
python prepare_data.py              # notebook 03's GSM8K data
python prepare_data.py --banking77  # notebook 02's Banking77 splits
python prepare_data.py --check      # verify what is on disk, build nothing
```

Notebook 05 builds its corpus through `crusoe.post_training_cookbook.datasets` instead.

## Cost and cleanup

A session holds GPUs from the moment you construct the `ServiceClient` until it ends, so
**every notebook ends with a `close()` cell; run it**. If your script exits without closing,
the session is released on its own about 15 minutes later. Constructing the client is the slow
step: it provisions dedicated GPUs for your session and blocks until they are ready, which
usually takes several minutes. The training notebooks declare their adapter on the session, so
that wait also builds it and creating the training client afterwards is instant.

`_check_notebooks.py` parses every code cell and checks that each relative path a notebook
references exists; the cookbook's tests run it.
