from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from .models import FailureReflection, NegativeMemoryItem, PositiveMemoryItem

# Log prefix for parse failures (non-fatal, pipeline continues)
_LOG_PREFIX = "[UEHRDualExtractor]"


def _extract_json(text: str) -> Any:
    if text is None:
        raise ValueError("Empty LLM output")
    s = text.strip()
    m = re.search(r"```json\s*(.*?)\s*```", s, re.DOTALL | re.IGNORECASE)
    if m:
        s = m.group(1).strip()
    try:
        return json.loads(s)
    except Exception:
        start = min([p for p in [s.find("["), s.find("{")] if p != -1], default=-1)
        if start == -1:
            raise
        end = max(s.rfind("]"), s.rfind("}"))
        if end == -1:
            raise
        return json.loads(s[start : end + 1])


def _safe_extract_json(text: str, context: str) -> Optional[Any]:
    """Parse JSON from LLM output; on any parse error log and return None so pipeline continues."""
    try:
        return _extract_json(text)
    except (json.JSONDecodeError, ValueError, TypeError) as e:
        print(f"{_LOG_PREFIX} WARNING: Failed to parse JSON ({context}): {e}. Continuing without this output.")
        return None


class UEHRDualExtractor:
    def __init__(self, llm, prompt_gen, max_positive: int = 5, max_negative: int = 5):
        self.llm = llm
        self.prompt_gen = prompt_gen
        self.max_positive = max_positive
        self.max_negative = max_negative

    def _call_llm(self, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        out = self.llm.run(messages, available_tools=None, n=1)
        if hasattr(out, "choices") and out.choices and hasattr(out.choices[0], "message"):
            return out.choices[0].message.content
        if isinstance(out, dict) and "output" in out:
            return out["output"]
        return str(out)

    def extract_positive(
        self,
        query: str,
        scored_steps: List[Tuple[int, float, str]],
        temperature_tau: float = 0.7,
    ) -> List[PositiveMemoryItem]:
        if not scored_steps:
            return []
        prompt = self.prompt_gen.positive_extraction_prompt(
            query=query,
            scored_steps=scored_steps,
            max_items=self.max_positive,
            temperature_tau=temperature_tau,
        )
        text = self._call_llm(prompt)
        data = _safe_extract_json(text, "positive extraction")
        if data is None or not isinstance(data, list):
            return []
        items: List[PositiveMemoryItem] = []
        for x in data[: self.max_positive]:
            if not isinstance(x, dict):
                continue
            items.append(
                PositiveMemoryItem(
                    pattern=str(x.get("pattern", "")).strip(),
                    reasoning=str(x.get("reasoning", "")).strip(),
                    applicable_when=str(x.get("applicable_when", "")).strip(),
                    step_num=x.get("step_num"),
                    S_t=x.get("S_t"),
                )
            )
        return [it for it in items if it.pattern and it.reasoning and it.applicable_when]

    def extract_negative(
        self,
        query: str,
        scored_steps: List[Tuple[int, float, str]],
        temperature_tau: float = 0.7,
    ) -> List[NegativeMemoryItem]:
        if not scored_steps:
            return []
        prompt = self.prompt_gen.negative_extraction_prompt(
            query=query,
            scored_steps=scored_steps,
            max_items=self.max_negative,
            temperature_tau=temperature_tau,
        )
        text = self._call_llm(prompt)
        data = _safe_extract_json(text, "negative extraction")
        if data is None or not isinstance(data, list):
            return []
        items: List[NegativeMemoryItem] = []
        for x in data[: self.max_negative]:
            if not isinstance(x, dict):
                continue
            sev = str(x.get("severity", "medium")).strip().lower()
            if sev not in {"low", "medium", "high"}:
                sev = "medium"
            items.append(
                NegativeMemoryItem(
                    mistake=str(x.get("mistake", "")).strip(),
                    why_wrong=str(x.get("why_wrong", "")).strip(),
                    better_approach=str(x.get("better_approach", "")).strip(),
                    severity=sev,
                    step_num=x.get("step_num"),
                    S_t=x.get("S_t"),
                )
            )
        return [it for it in items if it.mistake and it.why_wrong and it.better_approach]

    def reflect_failure(
        self,
        query: str,
        full_trajectory: List[str],
        step_scores_json: List[Dict[str, Any]],
        ground_truth: Any,
        model_output: Any,
    ) -> Optional[FailureReflection]:
        prompt = self.prompt_gen.failure_reflection_prompt(
            query=query,
            full_trajectory=full_trajectory,
            step_scores=step_scores_json,
            ground_truth=ground_truth,
            model_output=model_output,
        )
        text = self._call_llm(prompt)
        data = _safe_extract_json(text, "failure reflection")
        if data is None or not isinstance(data, dict):
            return None
        return FailureReflection(
            root_cause=str(data.get("root_cause", "")).strip(),
            critical_mistake_step=data.get("critical_mistake_step"),
            what_should_have_done=str(data.get("what_should_have_done", "")).strip(),
            lesson_learned=str(data.get("lesson_learned", "")).strip(),
        )

