from __future__ import annotations

import json
import math
import re
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Tuple

from .models import StepScore


def _extract_json(text: str) -> Any:
    """
    Extract JSON object/array from model output.
    Accepts raw JSON or ```json fenced blocks.
    """
    if text is None:
        raise ValueError("Empty LLM output")
    s = text.strip()
    # fenced
    m = re.search(r"```json\s*(.*?)\s*```", s, re.DOTALL | re.IGNORECASE)
    if m:
        s = m.group(1).strip()
    # try parse directly
    try:
        return json.loads(s)
    except Exception:
        # last resort: find first '[' or '{' and last ']' or '}'
        start = min([p for p in [s.find("["), s.find("{")] if p != -1], default=-1)
        if start == -1:
            raise
        end_bracket = s.rfind("]")
        end_brace = s.rfind("}")
        end = max(end_bracket, end_brace)
        if end == -1:
            raise
        return json.loads(s[start : end + 1])


class StepScorer:
    def __init__(
        self,
        llm,
        prompt_gen,
        alpha: float = 0.7,
        m: int = 1,
        beta: float = 3.0,
    ):
        self.llm = llm
        self.prompt_gen = prompt_gen
        self.alpha = alpha
        self.m = max(1, int(m))
        self.beta = beta

    def _call_llm(self, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        out = self.llm.run(messages, available_tools=None, n=1)
        # Normalize like RetroSum extractor
        if hasattr(out, "choices") and out.choices and hasattr(out.choices[0], "message"):
            return out.choices[0].message.content
        if isinstance(out, dict) and "output" in out:
            return out["output"]
        return str(out)

    def score_steps(
        self,
        query: str,
        steps: List[str],
        ground_truth: Optional[Any] = None,
    ) -> List[StepScore]:
        """
        Returns per-step StepScore with S in [0,1].

        Current implementation supports M=1 (no consistency) and M>1 (simple std-based consistency).
        """
        prompt = self.prompt_gen.step_scoring_prompt(query=query, steps=steps, ground_truth=ground_truth, m=self.m)
        samples: List[List[Dict[str, Any]]] = []

        for _ in range(self.m):
            text = self._call_llm(prompt)
            data = _extract_json(text)
            if not isinstance(data, list):
                raise ValueError(f"Step scoring must return a JSON array, got: {type(data)}")
            samples.append(data)

        # Aggregate
        # For each step, compute mean R/P/C (rounded) and optional consistency penalty via std of base score
        scores: List[StepScore] = []
        for idx in range(len(steps)):
            rs, ps, cs = [], [], []
            base_scores = []
            for sample in samples:
                item = sample[idx] if idx < len(sample) else None
                if not isinstance(item, dict):
                    continue
                r = int(item.get("R", 0))
                p = int(item.get("P", 0))
                c = int(item.get("C", 0))
                r = max(0, min(2, r))
                p = max(0, min(2, p))
                c = max(0, min(2, c))
                rs.append(r)
                ps.append(p)
                cs.append(c)
                base_scores.append((r + p + c) / 6.0)

            if not base_scores:
                r_mean = p_mean = c_mean = 0
                base = 0.0
                std = 0.0
            else:
                r_mean = round(sum(rs) / len(rs))
                p_mean = round(sum(ps) / len(ps))
                c_mean = round(sum(cs) / len(cs))
                base = sum(base_scores) / len(base_scores)
                mean = base
                var = sum((x - mean) ** 2 for x in base_scores) / (len(base_scores) + 1e-9)
                std = math.sqrt(var)

            if self.m == 1:
                final = base
            else:
                consistency = 1.0 / (1.0 + self.beta * std)
                final = self.alpha * base + (1.0 - self.alpha) * consistency

            final = max(0.0, min(1.0, float(final)))
            scores.append(StepScore(step_num=idx + 1, R=int(r_mean), P=int(p_mean), C=int(c_mean), S=final))

        return scores

    @staticmethod
    def split_steps(scores: List[StepScore], theta_high: float, theta_low: float) -> Tuple[List[int], List[int]]:
        high = [s.step_num for s in scores if s.S >= theta_high]
        low = [s.step_num for s in scores if s.S <= theta_low]
        return high, low

    @staticmethod
    def to_jsonable(scores: List[StepScore]) -> List[Dict[str, Any]]:
        return [asdict(s) for s in scores]

