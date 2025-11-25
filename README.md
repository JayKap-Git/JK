# G1-Scale: Tool-Augmented Graph Reasoning Prototype

This repository implements the software skeleton described in `NLP_2025_project_assignment___Group_1.pdf`. It focuses on the **Graph Traversal Tool (GTT)**, task generation utilities, and scaffolding for the LLM agent + RL training loop required by the four-week plan.

## Components

| Path | Purpose |
| --- | --- |
| `g1_scale/gtt.py` | Stateful NetworkX-based traversal tool exposing `get_neighbors`, `check_connectivity`, `run_bfs`, and `get_property`, with efficiency-aware logging. |
| `g1_scale/graphs.py` | Helpers for loading SNAP / Network Repository graphs into the GTT, including an automated downloader/cache. |
| `g1_scale/tasks.py` | Synthetic problem generation for shortest-path, diameter estimation, and connected components, producing SFT / RL-ready samples. |
| `g1_scale/llm.py` | Lightweight Hugging Face wrapper (`LLMPlanner`) that emits THINK steps given the current trajectory + observation. |
| `g1_scale/agent.py` | Tool-augmented agent loop that alternates THINK and TOOL CALL actions, optionally powered by the planner + downloader-backed graphs. |
| `g1_scale/rl/trainer.py` | GRPO-style trainer with actual PPO mathematics (clipped ratios, entropy bonus, gradient clipping) ready to wire into Torch policies. |

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Demo graph with heuristic THINK steps
python -m g1_scale.agent --graph demo-graph --task shortest_path

# SNAP/Network Repository graph plus LLM reasoning
python -m g1_scale.agent \
  --graph ego-Facebook \
  --graph-source download \
  --task shortest_path \
  --llm-model meta-llama/Llama-3.1-8B-Instruct \
  --llm-device auto
```

The CLI now supports:

- downloading one of the graphs cited in the assignment (e.g., `ego-Facebook`, `ca-GrQc`, `soc-advogato`) via `GraphDownloader`;
- routing THINK steps through any Hugging Face causal LM for realistic CoT traces;
- inspecting trajectory penalties that incorporate the per-call efficiency term required by RLVR.

## Next Steps

- Connect the planner-driven agent to an actual tokenizer/chat template (e.g., `AutoModelForCausalLM.generate` with conversation formatting).
- Replace the heuristic action selection with a real policy network that decides which GTT call to issue next, then feed its trajectories into `GRPOTrainer`.
- Add dataset scripts that batch-generate SFT samples per graph + task and push them to Hugging Face `datasets`.
- Instrument the trainer with experiment tracking (Weights & Biases, MLflow) and add evaluation harnesses for the held-out graphs referenced in the PDF.

All modules are pure Python and ready to be integrated into an RL training pipeline that follows the staged timeline in the PDF.

