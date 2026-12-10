# Training examples

Prepare data, train or fine-tune a model, and evaluate the result. Organize examples around the task and expected outcome rather than the underlying Crusoe service.

| <div align="center">Example</div> | <div align="center">Outcome</div> | <div align="center">Requirements</div> |
| --- | --- | --- |
| [PII redaction](pii-redaction/) | Prepare synthetic data, fine-tune a model, deploy it, and evaluate redaction against a baseline | Python environment, Crusoe Inference API key, and access to the training and deployment services used in the notebook; no local GPU |
| [Decision model](decision-model/) | Fine-tune a small model to pick a label, deploy it, and read a probability for every option from one request; evaluate accuracy, calibration, and confidence thresholds | Python environment, Crusoe Inference API key, project ID, and access to the training and deployment services; no local GPU |
| [Multipart dataset upload](multipart-dataset-upload/) | Upload a multi-gigabyte training file in parallel parts with the Uploads API, poll assembly, and get a file id ready for a fine-tuning job | Python environment and a Crusoe Inference API key; no local GPU |
| [Crusoe Managed Post-Training](crusoe-post-training/) | Write your own fine-tuning and RL loops against Crusoe Managed Post-Training, Crusoe's Tinker-compatible training API: sampling, supervised fine-tuning on Banking77, GRPO on GSM8K, and serving a saved checkpoint; plus a cookbook of ready-to-run RL recipes for code, maths and instruction following | Python environment and an Intelligence API key with Crusoe Managed Post-Training access; no local GPU |

Each notebook contains executable code, its own helpers, and a credentials template. Follow its README to configure it and inspect the steps that launch jobs or deployments before running them. Training, inference, and deployed resources can incur charges; each README explains cleanup and validation limits.

For the mechanics, start with [quantization and LoRA foundations](../../foundations/post-training/). For distributed training infrastructure, see the [TorchTitan solution](https://github.com/crusoecloud/solutions-library/tree/main/torchtitan-llama3_1-kubernetes-pytorchjob).

[All examples](../README.md)

