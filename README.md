# ToolPortBench

Benchmark and evaluation code for **"The Last Mile of Agent Interoperability: Tool Resolution as the Primary Barrier to Skill Portability"**.

ToolPortBench evaluates whether LLMs can map abstract capability intents (e.g., "send a message to a team channel") to platform-specific MCP tools (e.g., Slack's `post_message` or Google Chat's `send_chat_message`) — or correctly determine that no matching tool exists.

## Benchmark Overview

| | |
|---|---|
| **Intents** | 25 (15 hand-crafted + 10 from real ClawHub skills) |
| **Platforms** | GitHub, Notion, Slack, Google Workspace |
| **Tools** | 88 total across 4 MCP registries |
| **Tasks** | 100 (25 intents × 4 platforms) |
| **Task types** | Positive match + No-match (null) detection |

## Repository Structure

```
tool-resolution-bench/
├── data/
│   ├── benchmark.json          # Full 25-intent benchmark with ground truth
│   ├── tool_registries.json    # Tool descriptions for all 4 platforms (88 tools)
│   └── real_intents_raw.json   # Raw extracted intents before curation
├── scripts/
│   ├── run_llm_evaluation.py   # LLM-based evaluation (Strategy 1: Full-Context)
│   └── run_baselines.py        # Non-LLM baselines (TF-IDF, BM25, SBERT, etc.)
├── results/                    # Pre-computed results from the paper
│   ├── pilot_results.json      # DeepSeek-V3 pilot (60 tasks)
│   ├── multi_model_results.json # 3-model comparison (60 tasks)
│   └── embedding_baseline_results.json  # Dense retrieval baselines (100 tasks)
├── .env.example                # API key template
├── requirements.txt
└── LICENSE
```

## Quick Start

### 1. Setup

```bash
git clone https://github.com/anthropics/tool-resolution-bench.git
cd tool-resolution-bench
pip install -r requirements.txt

# Configure API keys
cp .env.example .env
# Edit .env with your API keys
```

### 2. Run LLM Evaluation

```bash
# Evaluate a model on the full benchmark (100 tasks)
python scripts/run_llm_evaluation.py --model deepseek-v3-2-251201

# Evaluate only hand-crafted intents (60 tasks, matching paper's Table 5)
python scripts/run_llm_evaluation.py --model deepseek-v3-2-251201 --hand-crafted-only

# Use a custom OpenAI-compatible endpoint
python scripts/run_llm_evaluation.py \
    --model gpt-4o \
    --api-key $OPENAI_API_KEY \
    --base-url https://api.openai.com/v1
```

### 3. Run Non-LLM Baselines

```bash
# TF-IDF and lexical baselines (no API key needed)
python scripts/run_baselines.py

# Include Sentence-BERT baseline (requires sentence-transformers)
pip install sentence-transformers
python scripts/run_baselines.py  # SBERT runs automatically if available
```

## Key Findings

1. **LLMs achieve 75–100% positive match accuracy** across all three model families, vastly outperforming lexical baselines (best: 25%).
2. **No-match detection is the key challenge**: raw accuracy ranges from 42.9% to 67.9%, revealing a universal "eager-matching" bias.
3. **Confidence thresholding** (θ ≥ 0.8) is a robust, model-agnostic mitigation that raises all models to 85–89% no-match detection.
4. **Dense retrieval baselines** (TF-IDF char n-gram, Sentence-BERT) achieve ~75–79% overall but only 54.8–65.6% match accuracy — confirming that rejection is a threshold problem, but matching requires semantic reasoning.

## Models Evaluated in the Paper

| Model | Provider | Overall (θ=best) | Match Acc. | No-Match Acc. |
|-------|----------|:-----------------:|:----------:|:-------------:|
| DeepSeek-V3 | DeepSeek | 81.7% (θ=0.9) | 78.1% | 85.7% |
| GLM-4.7 | Zhipu AI | 76.7% (θ=0.9) | 68.8% | 85.7% |
| Doubao Seed 2.0 | ByteDance | 80.0% (θ=0.8) | 75.0% | 85.7% |

## Citation

```bibtex
@article{yi2026toolresolution,
  title={The Last Mile of Agent Interoperability: Tool Resolution as the Primary Barrier to Skill Portability},
  author={Yi, Jie},
  journal={arXiv preprint},
  year={2026}
}
```

## License

MIT
