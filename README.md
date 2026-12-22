<a id="readme-top"></a>

<div align="center">

<img src="assets/banner.svg" alt="U-EHR" width="100%">

<h3>U-EHR: A Self-Evolving EHR Agent with Step-Level Credit Assignment<br>and UCB-Guided Memory Retrieval</h3>

Hao Wu\*, Zihan Wang\*, Ziyang Rao, Heyi Lin, Jinjing Zhu, Qianyi Cai, Yi Zhou, An Lin, Hao Wang, Hui Xiong

<sub>\* Equal contribution</sub>

[![Paper](https://img.shields.io/badge/Paper-ACM%20DL-0085CA?style=for-the-badge&logo=acm&logoColor=white)](https://doi.org/10.1145/3770855.3819038)
[![KDD 2026](https://img.shields.io/badge/KDD-2026-12395A?style=for-the-badge)](https://doi.org/10.1145/3770855.3819038)
[![Dataset](https://img.shields.io/badge/Dataset-AgentEHR--Bench-FFA15C?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/BlueZeros/AgentEHR-Bench)
[![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Built with Claude Code](https://img.shields.io/badge/Built%20with-Claude%20Code-D97757?style=for-the-badge&logo=claude&logoColor=white)](https://claude.com/claude-code)
[![License](https://img.shields.io/badge/License-MIT-2BB396?style=for-the-badge)](LICENSE)

[Overview](#overview) · [Method](#method) · [Results](#results) · [Quick start](#quick-start) · [Configuration](#configuration) · [Citation](#citation) · [Contact](#contact)

</div>

## Overview

U-EHR is an LLM agent for clinical tasks over electronic health records. It learns from its own cases: every finished trajectory is scored step by step, distilled into reusable experience, and retrieved for later patients.

- **Step-level trajectory scoring.** Each action is rated for relevance, progress and correctness.
- **Dual-polarity memory extraction.** High-scoring steps become patterns to follow, low-scoring steps become mistakes to avoid.
- **UCB-guided memory retrieval.** Memory selection is a multi-armed bandit that balances proven memories with under-used ones.

## Method

<div align="center">
<img src="assets/framework.png" alt="U-EHR framework" width="95%">
</div>

For each case, the agent:

1. **Retrieves** up to 3 positive and 2 negative memories and adds their lessons to the task prompt.
2. **Acts** in a ReAct loop over EHR tools, with a summary every 10 steps.
3. **Scores** each step after the case is finished, given the reference answer.
4. **Extracts** positive patterns and negative warnings, plus a reflection when the case failed.
5. **Updates** the memory bank and its retrieval statistics.

The three core formulas:

$$S_t = \frac{R_t + P_t + C_t}{6}$$

$$Q(m) = \gamma_1 \bar{S}_m + \gamma_2 \mathbb{I}[\mathrm{succ}(m)] + \gamma_3 \frac{|\mathcal{P}_m|}{|\mathcal{P}_m| + 1} + \gamma_4 \cdot \mathrm{HistSucc}(m)$$

$$\mathrm{UCB}(m) = (1-\lambda) \cdot \mathrm{sim}(\mathbf{e}_q, \mathbf{e}_m) + \lambda \cdot Q(m) + c \cdot \sqrt{\frac{\ln N}{n_m + 1}}$$

| Component | Code |
|---|---|
| Step scoring | [`uehr/step_scorer.py`](uehr/step_scorer.py) |
| Memory extraction and reflection | [`uehr/extractor_dual.py`](uehr/extractor_dual.py) |
| Quality score and UCB retrieval | [`uehr/retriever_ucb.py`](uehr/retriever_ucb.py) |
| Memory bank | [`uehr/consolidator.py`](uehr/consolidator.py) |
| Prompts | [`uehr/prompts.py`](uehr/prompts.py) |
| AgentEHR adapters | [`uehr/agentehr.py`](uehr/agentehr.py) |
| Full pipeline | [`uehr/agent.py`](uehr/agent.py) |

## Results

F1 of U-EHR on [AgentEHR-Bench](https://huggingface.co/datasets/BlueZeros/AgentEHR-Bench) (MIMIC-IV), from Table 1 of the paper:

| Backbone | Diagnoses | Labevents | Microbiology | Prescriptions | Procedures | Transfers | **Avg.** |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Qwen3-32B | 0.2429 | 0.1001 | 0.3017 | 0.0678 | 0.1691 | 0.2812 | **0.1938** |
| Qwen3-8B | 0.1297 | 0.1127 | 0.2141 | 0.0645 | 0.0496 | 0.2165 | **0.1312** |
| GPT-5-mini | 0.3348 | 0.1983 | 0.1521 | 0.0513 | 0.2357 | 0.1952 | **0.1946** |
| Grok-4-fast | 0.3993 | 0.2145 | 0.2506 | 0.0444 | 0.2859 | 0.2413 | **0.2393** |

[`released_runs/results.csv`](released_runs/results.csv) provides F1, precision, recall and run parameters for 15 of these settings.

## Quick start

### 1. Install

Requires Linux, an NVIDIA GPU, Python 3.10 and JDK 21.

```bash
git clone https://github.com/wuhao050698/U-EHR.git && cd U-EHR
pip install -r requirements.txt
bash scripts/setup.sh                # downloads AgentEHR into third_party/
export JAVA_HOME=/path/to/jdk-21
```

U-EHR runs on top of [AgentEHR](https://github.com/BlueZeros/AgentEHR). `setup.sh` checks out the tested commit and sets its model paths. To use an existing checkout, set `AGENTEHR_HOME` before running the scripts.

### 2. Get the data

```bash
hf download BlueZeros/AgentEHR-Bench --repo-type dataset --local-dir data/AgentEHR-Bench
```

**[AgentEHR-Bench](https://huggingface.co/datasets/BlueZeros/AgentEHR-Bench).** The experiments use `MIMICIVAgentBench/sample`, with 100 cases per task. The data is derived from MIMIC-IV, so keep it and all run outputs local, in line with the [PhysioNet](https://physionet.org/content/mimiciv/) data use terms.

**CN-EHR.** The Chinese dataset is not included in this repository. For research use, please contact [hwubx@connect.ust.hk](mailto:hwubx@connect.ust.hk).

### 3. Run

Start each command in its own terminal:

```bash
bash scripts/serve_vllm.sh Qwen/Qwen3-32B 4002   # model server
bash scripts/serve_mcp.sh 5000                   # EHR tool server
bash scripts/run.sh Qwen/Qwen3-32B               # U-EHR on all six tasks
```

The tool server downloads the MedRAG corpora to `data/MedRAG` on first start.

<details>
<summary><b>More options</b></summary>

<br>

```bash
# Selected tasks only
TASKS="labevents_100 transfers_100" bash scripts/run.sh Qwen/Qwen3-32B

# Print the commands without running them
DRY_RUN=1 bash scripts/run.sh Qwen/Qwen3-32B

# API backbone: no model server needed
cp .env.example .env        # add your own key and endpoint
set -a; source .env; set +a
bash scripts/run.sh gpt-5-mini
```

Give each parallel job its own tool server through `MCP_URL`.

</details>

Results are written to `results/sample/<model>/uehr/<task>/run1/`:

| File | Content |
|---|---|
| `scores.json` | F1, precision, recall, turns and token usage |
| `results.json` | Prediction and trajectory of every case |
| `memory_bank_uehr.json` | The evolved memory bank |
| `run_config_<time>.json` | All parameters of the run |

### 4. Test

```bash
python -m unittest discover -s tests
```

The tests run on synthetic data and need no model or GPU.

## Configuration

`scripts/run.sh` uses the settings of the paper:

| Parameter | Value | Flag |
|---|---|---|
| Score thresholds θ⁺, θ⁻ | 0.7, 0.3 | `--uehr_theta_high`, `--uehr_theta_low` |
| Retrieved memories k⁺, k⁻ | 3, 2 | `--uehr_top_k_positive`, `--uehr_top_k_negative` |
| Quality weight λ | 0.3 | `--uehr_lambda` |
| Exploration coefficient c | 1.414 | `--uehr_ucb_c` |
| Quality weights γ₁–γ₄ | 0.4, 0.2, 0.2, 0.2 | `--uehr_gamma1` … `--uehr_gamma4` |
| Success threshold (F1) | 0.2 | `--uehr_success_f1_threshold` |
| Embedding model | BAAI/bge-m3 | `EMBEDDING_MODEL` |
| Maximum steps | 100 | `--max_exec_steps` |
| Temperature | 0.7 | `--temperature` |

Append any flag to `run.sh` to override it, for example `bash scripts/run.sh Qwen/Qwen3-32B --uehr_lambda 0.5`.

## Citation

```bibtex
@inproceedings{wu2026uehr,
  title     = {U-EHR: A Self-Evolving EHR Agent with Step-Level Credit Assignment and UCB-Guided Memory Retrieval},
  author    = {Wu, Hao and Wang, Zihan and Rao, Ziyang and Lin, Heyi and Zhu, Jinjing and Cai, Qianyi and Zhou, Yi and Lin, An and Wang, Hao and Xiong, Hui},
  booktitle = {Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.2},
  pages     = {12420--12431},
  year      = {2026},
  publisher = {ACM},
  doi       = {10.1145/3770855.3819038}
}
```

## Acknowledgments

U-EHR builds on [AgentEHR / RetroSum](https://github.com/BlueZeros/AgentEHR), which provides the agent framework, the EHR tool server, the execution loop and the benchmark. We thank the authors for their work. This release was organized and tested with [Claude Code](https://claude.com/claude-code).

Please also cite AgentEHR:

```bibtex
@misc{liao2026agentehr,
  title         = {AgentEHR: Advancing Autonomous Clinical Decision-Making via Retrospective Summarization},
  author        = {Yusheng Liao and Chuan Xuan and Yutong Cai and Lina Yang and Zhe Chen and Yanfeng Wang and Yu Wang},
  year          = {2026},
  eprint        = {2601.13918},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL}
}
```

## Contact

For questions about the code or the paper, open an issue or email Hao Wu at [hwubx@connect.ust.hk](mailto:hwubx@connect.ust.hk).

## License

The U-EHR code is released under the [MIT License](LICENSE). AgentEHR is downloaded separately and is not part of this repository. The [paper](https://doi.org/10.1145/3770855.3819038) and the framework figure are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

<p align="right"><a href="#readme-top">Back to top ↑</a></p>
