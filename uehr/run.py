"""Evaluate U-EHR on AgentEHR-Bench:  python -m uehr.run --help

AgentEHR provides the benchmark loop, the tool client and the metric. Its location is taken from
AGENTEHR_HOME (default: third_party/AgentEHR, created by scripts/setup.sh).
"""
import ast
import asyncio
import importlib.util
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AGENTEHR_SRC = Path(os.environ.get("AGENTEHR_HOME") or ROOT / "third_party" / "AgentEHR").resolve() / "src"
if not (AGENTEHR_SRC / "agentlite").is_dir():
    raise SystemExit(f"AgentEHR not found in {AGENTEHR_SRC.parent}. Run: bash scripts/setup.sh")
sys.path.insert(0, str(AGENTEHR_SRC))

import agentlite.agents as agents  # noqa: E402
from transformers import HfArgumentParser  # noqa: E402

from .agent import MCPUEHRAgent  # noqa: E402
from .agentehr import get_llm_backend  # noqa: E402

# AgentEHR's evaluation script is called `test.py`; load it by path to avoid Python's own `test` package.
_spec = importlib.util.spec_from_file_location("agentehr_eval", AGENTEHR_SRC / "test.py")
agentehr_eval = importlib.util.module_from_spec(_spec)
sys.modules["agentehr_eval"] = agentehr_eval
_spec.loader.exec_module(agentehr_eval)

# Model answers are parsed as Python literals only, never executed.
agentehr_eval.eval = ast.literal_eval
sys.modules["agentlite.agents.MCPRetroSumAgent"].eval = ast.literal_eval

agents.AGENT_TYPE["mcp_uehr"] = MCPUEHRAgent
agents.get_llm_backend = get_llm_backend


def option(default, text):
    return field(default=default, metadata={"help": text})


@dataclass
class UEHRConfig(agentehr_eval.AgentConfig):
    agent_type: str = option("mcp_uehr", "Agent to run")
    uehr_top_k_positive: int = option(3, "Positive memories to retrieve (k+)")
    uehr_top_k_negative: int = option(2, "Negative memories to retrieve (k-)")
    uehr_lambda: float = option(0.3, "Weight of Q(m) against similarity")
    uehr_ucb_c: float = option(1.414, "UCB exploration coefficient c")
    uehr_gamma1: float = option(0.4, "Q(m) weight: average step score")
    uehr_gamma2: float = option(0.2, "Q(m) weight: task success")
    uehr_gamma3: float = option(0.2, "Q(m) weight: number of positive items")
    uehr_gamma4: float = option(0.2, "Q(m) weight: historical retrieval success")
    uehr_theta_high: float = option(0.7, "Steps above this score are positive")
    uehr_theta_low: float = option(0.3, "Steps below this score are negative")
    uehr_step_alpha: float = option(0.7, "Weight of the score against its consistency (used when uehr_step_m > 1)")
    uehr_step_m: int = option(1, "Samples per step score")
    uehr_consistency_beta: float = option(3.0, "Consistency decay (used when uehr_step_m > 1)")
    uehr_weight_temperature: float = option(0.7, "Temperature of the step weights in memory extraction")
    uehr_success_f1_threshold: float = option(0.2, "A case succeeds when its F1 reaches this value")


def parse_args():
    parser = HfArgumentParser((agentehr_eval.ModelConfig, agentehr_eval.DataConfig, UEHRConfig))
    model, data, agent = parser.parse_args_into_dataclasses()
    data.exp_name = data.exp_name or agent.agent_type
    data.data_name = Path(data.data_path).stem
    data.output_path = os.path.join(data.output_path, data.data_name, data.exp_name)
    os.makedirs(data.output_path, exist_ok=True)
    return model, data, agent


async def evaluation(model, data, agent):
    agentehr_eval.error_logger = agentehr_eval.setup_logging(os.path.join(data.output_path, "error.log"))
    await agentehr_eval.evaluation(model, data, agent)


def main():
    model, data, agent = parse_args()
    config = {"model": vars(model), "data": vars(data), "agent": vars(agent)}
    path = Path(data.output_path) / f"run_config_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    asyncio.run(evaluation(model, data, agent))


if __name__ == "__main__":
    main()
