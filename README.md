# AGMR

Official implementation of **Mechanistic Attention Guidance for Agent Memory Refinement**.

[arXiv:2607.17621](https://arxiv.org/abs/2607.17621) · [Paper PDF](https://arxiv.org/pdf/2607.17621) · [BibTeX](#citation)

This repository implements **Attention-Guided Memory Refinement (AGMR)**, a framework for improving trajectory memory in LLM agents. AGMR uses retrieval-head attention as a mechanistic signal for measuring how retrieved memory is actually used during task execution. These signals are aggregated into a **context utilization matrix**, which guides targeted segment-level memory correction, enhancement, and simplification.

> Note: The codebase is still being organized and may change as the paper artifact is polished.

## Overview

Existing self-evolving memory systems usually rely on text-only signals such as trajectories, reflections, and model-generated explanations. AGMR instead augments textual analysis with execution-time attention evidence. This helps reduce ungrounded error attribution and avoids editing memory segments that were not actually involved in the model's decision.

This repository contains:

- `eval_agent/`: evaluation and memory update pipeline for ALFWorld, SciWorld, and WebShop style tasks.
- `eval_agent/configs/`: task and model configuration files.
- `eval_agent/utils/trajectory_updater.py`: memory analysis, modification, and update utilities.
- `fastchat/`: local FastChat inference server with attention hook support.
- `data/`: memory files, task lists, and generated memory update artifacts.
- `outputs_enhanced_100/`: default output directory for logs, per-task results, update conversations, and attention scores.

## Method Summary

AGMR follows four main steps:

1. Retrieve a trajectory memory entry for the current task and segment it into interaction units.
2. Run the agent with the retrieved memory while collecting attention from selected retrieval heads.
3. Build a context utilization matrix whose rows are memory segments and whose columns are execution steps.
4. Refine memory according to the task outcome and verify each candidate update by re-executing the task.

For failed executions, AGMR uses the matrix to distinguish three memory-use patterns:

- **Attended but wrong**: the model attends to the relevant segment, but that segment is misleading or ambiguous. AGMR corrects or clarifies the attended segment.
- **Missed relevant memory**: the useful segment exists but receives weak attention at the critical step. AGMR rewrites the segment to improve salience and retrievability.
- **Distracted by irrelevant memory**: irrelevant segments attract strong attention and interfere with the decision. AGMR strengthens the useful segment and rewrites the distractor as a clearer guardrail.

For successful executions, AGMR screens semantically redundant segments using benchmark-specific attention criteria. It keeps an edit only if re-execution preserves success.

## Experimental Scope

The paper evaluates AGMR on interactive decision-making benchmarks:

- **ALFWorld**: embodied household interaction.
- **SciWorld**: science-oriented multi-step reasoning.
- **WebShop**: web-based product search and decision making.

The main backbone models are `Qwen/Qwen2.5-7B-Instruct` and `meta-llama/Llama-3.1-8B-Instruct`. The initial memory base is raw trajectory memory; AGMR refines this memory offline using training tasks and then uses the refined memory for evaluation. In the paper, AGMR improves both task performance and memory efficiency compared with text-only memory refinement baselines and raw trajectory memory.

## Environment

Install the project dependencies in your Python environment. The exact package set depends on your model backend and benchmark environment, but the evaluation code requires:

```bash
pip install -r eval_agent/requirements.txt
```

You also need the dependencies required by FastChat, Transformers, PyTorch, and the target benchmark environment such as ALFWorld.

The experiments in the paper were run on large-memory NVIDIA GPUs. Qwen-7B and Llama-8B generally require less than 24 GB of VRAM for the serving setup, while total AGMR runtime depends on the benchmark, backbone model, number of refinement tasks, and update-model API latency.

## Step 1: Configure Retrieval Heads

See [Retrieval-head selection and intervention experiments](agmr_experiments/README.md) for the training-trajectory workflow, head rankings and the experiments in Sections 2.3 and 2.4.

Edit `eval_agent/configs/model/fastchat.json`. For Qwen2.5-7B-Instruct, one example configuration is:

```json
{
    "agent_class": "FastChatAgent",
    "config": {
        "controller_address": "http://localhost:21001",
        "model_name": "Qwen/Qwen2.5-7B-Instruct",
        "attention_use_hooks": true,
        "max_new_tokens": 512,
        "temperature": 0.0,
        "attention_selected_heads": [[17, 18], [17, 19], [19, 15], [19, 17], [19, 22]]
    }
}
```

`attention_selected_heads` specifies the retrieval head indices used to construct the context utilization matrix. Each pair is `[layer_index, head_index]`.

For Llama-3.1-8B-Instruct, you can instead use:

```json
{
  "agent_class": "FastChatAgent",
  "config": {
    "controller_address": "http://localhost:21003",
    "model_name": "meta-llama/Llama-3.1-8B-Instruct",
    "max_new_tokens": 512,
    "temperature": 0.0,
    "attention_use_hooks": true,
    "attention_selected_heads": [[13, 6], [14, 13], [14, 29], [14, 31], [13, 1]]
  }
}
```

If you change the FastChat controller address, also update `controller_address` in this file.

## Step 2: Start the FastChat Controller

Default controller:

```bash
python -m fastchat.serve.controller
```

Custom host or port:

```bash
python -m fastchat.serve.controller --host 0.0.0.0 --port 21003
```

If you use a custom controller port, start the worker with the same `--controller-address`, and set the same address in `eval_agent/configs/model/fastchat.json`.

## Step 3: Start the Model Worker

Start a local model worker:

```bash
CUDA_VISIBLE_DEVICES=0 python -m fastchat.serve.model_worker \
  --model-path /path_to_your_model \
  --model-name Qwen/Qwen2.5-7B-Instruct \
  --port 21002 \
  --worker-address http://localhost:21002 \
  --controller-address http://localhost:21001 \
  --num-gpus 1
```

If your controller is running on another port, for example `21003`, use:

```bash
--controller-address http://localhost:21003
```

The `--model-name` value should match the model name used by `eval_agent/configs/model/fastchat.json` and `--model_name` in the evaluation command.

## Step 4: Run AGMR Memory Refinement

Run the ALFWorld offline memory refinement pipeline:

```bash
python -m eval_agent.main \
  --agent_config fastchat \
  --model_name Qwen/Qwen2.5-7B-Instruct \
  --exp_config alfworld \
  --split train \
  --use_memory \
  --use_embedding \
  --memory_path /path_to/alfworld_traj_memory.json \
  --update \
  --update_agent_type api \
  --update_api_key "your_key" \
  --update_api_base "your_api_base" \
  --update_model_name "gemini-3.1-pro-preview" \
  --update_temperature 1 \
  --update_thinking \
  --update_thinking_level high \
  --memory_output_path data/alfworld_trajectories_modified_v2.json \
  --task_ids_file /path_to/alfworld_train_set.csv \
  --verbose \
  --save_update_conv
```

Important arguments:

- `--agent_config fastchat`: uses `eval_agent/configs/model/fastchat.json`.
- `--memory_path`: input trajectory memory file.
- `--memory_output_path`: output file for refined memory trajectories.
- `--task_ids_file`: task selection file. CSV mode uses the first column as the forced memory task name and the remaining columns as task IDs.
- `--save_update_conv`: saves analysis and modification conversations under the output directory.

Do not commit real API keys. Prefer environment variables or local shell wrappers when running experiments.

This command executes training tasks with retrieved memory, collects the context utilization matrix, calls the update model for semantic reflection and attention-guided refinement, verifies candidate updates through re-execution, and writes the accepted memory changes to `--memory_output_path`.

During refinement, AGMR writes two cache files next to the memory file:

- `simplest_mem.json`: records memory entries that have already reached the simplest form.
- `simplified_segments.json`: records segment indices that have already been simplified.

These files reduce API cost by skipping repeated simplification for memory or segments that are already considered simplest. Before starting a new independent run, clear them to avoid carrying stale skip records into the next experiment:

```bash
printf '[]\n' > data/simplest_mem.json
printf '{"records": {}}\n' > data/simplified_segments.json
```

If your `--memory_path` is outside `data/`, clear the `simplest_mem.json` and `simplified_segments.json` files in the same directory as that memory file.

## Step 5: Evaluate Refined Memory

After generating an AGMR-refined memory file, evaluate it on the test split:

```bash
python -m eval_agent.main \
  --agent_config fastchat \
  --model_name Qwen/Qwen2.5-7B-Instruct \
  --exp_config alfworld \
  --split test \
  --verbose \
  --use_memory \
  --use_embedding \
  --memory_path /path_to/alfworld_agmr_memory_qwen.json
```

For evaluation, `--memory_path` should point to the refined AGMR memory file, such as `data/alfworld_agmr_memory_qwen.json`.

## Outputs

The main run output directory contains:

- `log.txt`: run log.
- `<task_id>.json`: per-task execution result.
- `conv/`: saved memory update conversations when `--save_update_conv` is enabled.
- `attention_score/`: per-head attention scores used by the update pipeline.

The refined memory file is written to `--memory_output_path`.

By default, the main run output directory is constructed in `eval_agent/main.py` as:

```python
output_path = os.path.join("outputs_enhanced_100", agent_config['config']['model_name'].replace('/', '_'), output_suffix)
```

Modify this line in `main.py` if you want to save logs and task results somewhere else.

## Attention Tracking

Attention tracking is enabled during update runs through `--update`. It can also be enabled without memory updating by passing:

```bash
--track_attention
```

When attention tracking is active, `FastChatAgent` sends the configured `attention_selected_heads` to the FastChat worker as `selected_heads`. The worker normalizes these indices and uses attention hooks to collect segment-level and per-head attention statistics.

In the paper, retrieval heads are selected by scoring how strongly each head attends from the prompt's last token to annotated key memory snippets in a retrieval supervision set. The top-scoring heads are then used as `attention_selected_heads` for downstream context utilization tracking.

## Notes

- `--split train` refers to the benchmark data split. It does not invoke `fastchat/train`.
- `fastchat/train` is only needed for model training or fine-tuning scripts.
- `fastchat/modules` is needed by the FastChat serving code and should not be removed.
- If you change controller ports, update all three places consistently: the controller command, the worker `--controller-address`, and `fastchat.json`.
- Clear `simplest_mem.json` and `simplified_segments.json` between independent runs if you do not want previous simplification-cache decisions to affect the next run.

## Citation

If you use this code, please cite the paper:

```bibtex
@article{hong2026agmr,
  title   = {Mechanistic Attention Guidance for Agent Memory Refinement},
  author  = {Hong, Yechao and Qiu, Haiquan and Wang, Yaqing and Yao, Quanming},
  journal = {arXiv preprint arXiv:2607.17621},
  year    = {2026},
  url     = {https://arxiv.org/abs/2607.17621}
}
```
