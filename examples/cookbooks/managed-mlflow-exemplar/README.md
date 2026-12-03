# Tracking LLM training jobs with Crusoe Managed MLflow

[Exemplar-performance](https://github.com/dsx-ai-factory/exemplar-performance/tree/v26.10.01) is NVIDIA's set of training and inference benchmarks. Its training recipes run through Megatron-Bridge, and Megatron-Bridge already has an MLflow client built in.

So adding tracking is not an integration project. You install the benchmark the way NVIDIA documents it, then add three connection variables (plus one optional async-logging flag) and a few logger settings to the `llmb-run submit` command you were going to run anyway. Nothing in the benchmark changes, and the additions are the same on Slurm and on Kubernetes.

The companion blog post runs the Nemotron 3.5 Lightning 30B pretraining recipe on 16 NVIDIA H200s under Crusoe Managed Slurm. This guide uses the same workload.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg">
  <img src="assets/architecture.svg" alt="A benchmark runs on a Slurm or Kubernetes cluster on Crusoe, training with Megatron-Bridge inside the NeMo container. The MLflow client built into Megatron-Bridge sends params, metrics and tags over HTTPS to Crusoe Managed MLflow." width="1000">
</picture>

## What you need

**A cluster on Crusoe Cloud**, either Slurm or Kubernetes. Our test cluster was two nodes with 8 H200s each, running [Crusoe Managed Slurm](https://docs.crusoe.ai/orchestration/slurm/overview).

**GPUs that the recipe covers.** v26.10.01 publishes workload tables for GB300, GB200, B300, B200 and H100. There is no A100 table, and the installer does not accept one. H200 is Hopper, so on an H200 cluster pick `h100` when the installer asks for the GPU type. For Nemotron 3.5 Lightning 30B (`pretrain_nemotron3.5`, size `30b`) that gives:

| GPU family | Precisions | Scales (exact) |
| --- | --- | --- |
| GB300, GB200, B300, B200 | bf16, fp8 | 8, 16, 32, 64 GPUs |
| H100, H200 | bf16 only | 16, 32, 64 GPUs |

So on Hopper the smallest run is 16 GPUs, which is two 8-GPU nodes. The recipe trains on synthetic data, so there is no dataset or checkpoint to download, only the tokenizer and model config.

**Either scheduler works for this workload.** Scheduler support is set per workload, and most exemplar-performance training recipes are Slurm only. Nemotron 3.5 Lightning is one of the few that also runs on Kubernetes: its `metadata.yaml` sets `execution_targets: [slurm, kubernetes]` with no per-GPU override, so H100 and H200 are included. Other recipes pin H100 to `[slurm]` because their H100 configs use pre-nvcre Megatron-Bridge commits; this one does not. Our tested run was on Slurm. If you want to try a different recipe on Kubernetes, check `execution_targets` in its `metadata.yaml` first: at v26.10.01 every other Kubernetes-capable training workload is Blackwell only.

**The software exemplar-performance expects.** The full list is in its [Prerequisites](https://github.com/dsx-ai-factory/exemplar-performance/tree/v26.10.01#prerequisites). Split by where it has to be:

| Where | What |
| --- | --- |
| The host you run `install.sh` on | **Linux**, Bash 4.2 or newer, Git and Git LFS, and an [NGC account](https://org.ngc.nvidia.com/setup) for the container images. A stock macOS laptop will not do: it ships Bash 3.2. Use the Slurm login or compute node, or any Linux box whose kubeconfig points at the cluster. You do not need to install Python yourself, since `install.sh` fetches `uv` and builds its own Python 3.12 environment. |
| The GPU nodes | CUDA 12.3+ (12.8+ recommended), NVIDIA driver 535.129.03+, NCCL 2.19.4+, OFED 5.9+ |
| Slurm | Slurm 22.x+ built `--with-pmix` (check with `srun --mpi=list`), the `task/affinity` plugin, [Enroot](https://github.com/NVIDIA/enroot/) 4.0.0+ with its [extra hooks](https://github.com/NVIDIA/enroot/tree/main/conf/hooks/extra) in `/etc/enroot/hooks.d/`, and [Pyxis](https://github.com/NVIDIA/pyxis) |
| Kubernetes | `kubectl`, `helm` and `nvcrectl` on the installer host's `PATH`, plus the [KAI Scheduler](https://github.com/kai-scheduler/KAI-Scheduler) on the cluster (step 2). `nvcrectl` is NVIDIA's nvcre control tool and is not on a public download page; ask your NVIDIA contact for it. |

**A Managed MLflow workspace and a Crusoe API key**, both created in the [Crusoe Console](https://console.crusoecloud.com/). Managed MLflow is in private preview, so [request access](https://www.crusoe.ai/managed-mlflow/request) if your organization does not have it yet.

**A Hugging Face token.** The installer prompts for `HF_TOKEN` and uses it to fetch the tokenizer and config without hitting unauthenticated rate limits. The [Nemotron 3.5 Lightning repo](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16) is not gated, so no access request is needed.

## 1. Get to the cluster

**Slurm:** SSH to the login node.

```bash
ssh <user>@<login-node>
```

**Kubernetes:** point your kubeconfig at the cluster by name.

```bash
crusoe kubernetes clusters get-credentials <your cluster name>
kubectl config use-context <your cluster name>
kubectl get nodes
```

Add `--project-name <project>` if your Crusoe account has more than one project.

## 2. Install exemplar-performance

### Kubernetes only: install the KAI Scheduler first

Multi-node jobs need gang scheduling so that all pods of a job start together. The installer records `gang_scheduler_name: kai-scheduler` but does not install or check for it, so without this step job pods sit in `Pending` forever.

```bash
kubectl get pods -n kai-scheduler
```

If that namespace is empty or missing, install it (cluster-admin permissions required) and wait for the pods to reach `Running`:

```bash
export KAI_VERSION=v0.18.2
helm upgrade -i kai-scheduler \
  oci://ghcr.io/kai-scheduler/kai-scheduler/kai-scheduler \
  -n kai-scheduler --create-namespace \
  --version $KAI_VERSION
```

### Both schedulers: install the benchmark

On Slurm, run this from a compute node rather than the login node, since it pulls large container images.

```bash
sudo apt-get install -y git-lfs
git clone --branch v26.10.01 https://github.com/dsx-ai-factory/exemplar-performance
cd exemplar-performance
export HF_TOKEN=<your huggingface token>
./install.sh
```

`install.sh` first installs `uv`, builds a Python 3.12 virtualenv called `llmb_venv` one directory above the repo, and puts `llmb-run` and `llmb-install` in it. Then it turns interactive, and the first question is the cluster type:

```text
Cluster Type
------------
 'slurm':      Jobs are submitted to a SLURM-managed cluster.
 'kubernetes': Jobs run as Kubernetes WorkloadRun custom resources (nvcre/nvcrectl).
```

After that it asks for the GPU type (`h100` for an H200 cluster), a workload directory, which becomes `$LLMB_INSTALL` and holds every artifact from here on, and the workloads to install. Select `pretrain_nemotron3.5`. Slurm also asks for your account and partition. Kubernetes asks for the namespace to submit into, a kubeconfig path, image pull secret names, an NGC API key if you named pull secrets, an optional PVC, and whether to run `nvcrectl setup init`. Answers are written to `cluster_config.yaml` in `$LLMB_INSTALL`.

It needs a terminal, so do not pipe anything into it. If it exits with `Error: EOFError`, it was reading a prompt from an empty stdin.

Check the install. On an H100 or H200 cluster it should list:

```bash
# source ../llmb_venv/bin/activate
# llmb-run list
Available workloads:
==================================================

pretrain_nemotron3.5:
  30b:
    Data types: bf16
    Scales: 16, 32, 64 (exact matches only)

```

Every workload, model size, data type and scale you selected should appear. If the virtualenv is somewhere else, its path is under `workloads.config.<workload>.venv_path` in `cluster_config.yaml`.

## 3. Point it at Crusoe Managed MLflow

These three variables are the entire connection. Keep them in a file readable only by the job's user and source it at submit time.

```bash
export MLFLOW_TRACKING_URI=https://api.mlflow.crusoecloud.com
export MLFLOW_TRACKING_TOKEN=<your crusoe api key>
export MLFLOW_WORKSPACE=<your workspace name>
export EXPERIMENT=<your experiment name>
```

`MLFLOW_WORKSPACE` is what puts the run in your team's workspace. A workspace is MLflow's multi-tenancy boundary, so experiments, runs and registered models inside one are not visible from any other. Setting it makes the client attach an `X-MLflow-Workspace` header to every request.

## 4. Submit the benchmark with tracking on

The `--env` flags carry the connection into the job. The `--mbridge-arg` settings are what make Megatron-Bridge open the run. Both are ordinary `llmb-run submit` options, so the benchmark command is otherwise unchanged.

### Slurm

The command from the companion blog post: Nemotron 3.5 Lightning 30B, bf16, 16 GPUs.

```bash
cd $LLMB_INSTALL
llmb-run submit -w pretrain_nemotron3.5 -s 30b --dtype bf16 --scale 16 \
  --env MLFLOW_TRACKING_URI="$MLFLOW_TRACKING_URI" \
  --env MLFLOW_TRACKING_TOKEN="$MLFLOW_TRACKING_TOKEN" \
  --env MLFLOW_WORKSPACE="$MLFLOW_WORKSPACE" \
  --env MLFLOW_ENABLE_ASYNC_LOGGING=true \
  --mbridge-arg "logger.mlflow_experiment=$EXPERIMENT" \
  --mbridge-arg 'logger.mlflow_run_name=pretrain-nemotron3.5-bf16-16gpu-job$SLURM_JOB_ID' \
  --mbridge-arg 'logger.mlflow_tags={slurm_job_id:job$SLURM_JOB_ID}' \
  --mbridge-arg logger.mlflow_log_artifacts=false
```

`$SLURM_JOB_ID` sits inside single quotes so that your shell leaves it alone and it is filled in inside the job. `MLFLOW_ENABLE_ASYNC_LOGGING` makes the client send metrics in the background so logging does not add to step time. `logger.mlflow_log_artifacts=false` keeps checkpoints out of the tracking server, which is for metadata, not large model binaries.

On Blackwell you can run it again with `--dtype fp8` to get a second run to compare against. On Hopper the recipe is bf16 only, so vary `--scale` instead.

### Kubernetes

The same workload and the same MLflow additions. There is no `SLURM_JOB_ID` in a pod, so drop the job ID from the run name and the tags:

```bash
cd $LLMB_INSTALL
llmb-run submit -w pretrain_nemotron3.5 -s 30b --dtype bf16 --scale 16 \
  --env MLFLOW_TRACKING_URI="$MLFLOW_TRACKING_URI" \
  --env MLFLOW_TRACKING_TOKEN="$MLFLOW_TRACKING_TOKEN" \
  --env MLFLOW_WORKSPACE="$MLFLOW_WORKSPACE" \
  --env MLFLOW_ENABLE_ASYNC_LOGGING=true \
  --mbridge-arg "logger.mlflow_experiment=$EXPERIMENT" \
  --mbridge-arg "logger.mlflow_run_name=pretrain-nemotron3.5-bf16-16gpu" \
  --mbridge-arg logger.mlflow_log_artifacts=false
```

A `--mbridge-arg` value cannot contain whitespace, so quote the whole option when it holds shell syntax.

## 5. Watch the job

```bash
llmb-run jobs                        # every job, with status, elapsed time, s/iter and TFLOPS/GPU
llmb-run jobs show <job_id>          # one job in full
llmb-run jobs log <job_id> --follow  # tail its training log
```

On Kubernetes you can also look at the pods, in the namespace you gave the installer:

```bash
kubectl get pods -n <namespace>
kubectl logs -f <pod-name> -n <namespace>
```

The recipe runs 50 steps by default and then stops.

## 6. What lands in MLflow

Open the MLflow UI from the Crusoe Console and pick your workspace and experiment.

Each run carries the flattened training configuration as params: model shape, parallelism, optimizer, dataset, precision, every field Megatron-Bridge resolves at startup. Our Nemotron 3.5 run had 805 of them. Put two runs side by side and the UI shows which values differ.

Metrics stream in alongside, one point per logging interval. Seven come from any Megatron-Bridge run: `lm loss`, `iteration-time`, `grad-norm`, `learning-rate`, `batch-size`, `loss-scale` and `samples vs steps`. Nemotron 3.5 adds eight more that nobody asked for, because Megatron-Bridge logs whatever the model reports:

- `load_balancing_loss` and `seq_load_balancing_loss`, from the mixture-of-experts routing
- loss, acceptance rate and cumulative acceptance rate for each of the two multi-token prediction (MTP) layers

On Slurm, the `slurm_job_id` tag and the run name ending in the job ID are filled in from the scheduler's environment. That is what lets you line a run in the dashboard up against `sacct` and the job's log directory.

For reference, our run on 16 H200s:

| Slurm job | Precision | Step time (s) | Final lm loss |
| --- | --- | --- | --- |
| 41 | bf16 | 18.68 | 0.0195 |

## References

- [exemplar-performance v26.10.01](https://github.com/dsx-ai-factory/exemplar-performance/tree/v26.10.01)
- [Nemotron 3.5 Lightning recipe](https://github.com/dsx-ai-factory/exemplar-performance/blob/v26.10.01/nemotron3.5/README.md)
- [llmb-run options](https://github.com/dsx-ai-factory/exemplar-performance/blob/v26.10.01/cli/llmb-run/README.md)
- [Getting started with Crusoe Managed MLflow](https://www.crusoe.ai/resources/blog/getting-started-crusoe-managed-mlflow)
- [Crusoe Managed MLflow cookbook](../managed-mlflow/)
- [Megatron-Bridge](https://github.com/NVIDIA-NeMo/Megatron-Bridge)
- [Cookbooks](../)
