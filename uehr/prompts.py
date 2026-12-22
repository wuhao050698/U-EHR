from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


# UEHR unified task guidelines (injected into user message; applies to all task types).
# Do not modify shared task_prompt.py.
UEHR_UNIFIED_GUIDELINES = """
## UEHR Guidelines (All Tasks)

**Evidence sources:** For the current task, gather evidence from the EHR tables that are relevant to the task goal (e.g. `diagnoses_icd`, `diagnosis`, `procedures_icd`, `labevents`, `prescriptions`/`emar`, `microbiologyevents`, `radiology`/`radiology_detail`, `transfers`, `poe`, `admissions` with text/chief complaint, `discharge` or note tables). Use **only clinical terms** (symptoms, diagnoses, procedure names, lab names, drug names, imaging indications, acuity, etc.) or medication-derived clues as queries for the **candidate table** indicated in the task. Do not use administrative or location-only values (e.g. `curr_service`, `careunit`, `admission_location`, `eventtype`) as the sole query unless the task is explicitly about location/transfer and you combine them with clinical context.

**Including candidates:** When using `get_candidates_by_semantic_similarity`, include in your final list **all** official names from the tool results that have semantic_similarity >= 0.5 and that support the evidence you queried (do not limit to only the single top result per query). Your final answer must contain only names returned by the candidate tools.

**When there is no clinical evidence:** If after checking the relevant EHR tables you find **no** clinical terms and **no** task-relevant clues (e.g. no medications that imply a diagnosis or treatment category), call `finish` with an **empty list []**. If you have only indirect clues (e.g. medication names that suggest a clinical concept), query the candidate table with that concept and include any matching official names from the tool results.
""".strip()


@dataclass
class UEHRPromptGen:
    """
    Prompt builder for U-EHR:
    - Step-level scoring (R/P/C -> S_t)
    - Dual-polarity extraction (positive/negative)
    - Failure reflection
    - Memory injection formatting
    """

    max_positive_items: int = 5
    max_negative_items: int = 5

    def get_task_guidelines(self, task_name: str) -> str:
        """Return UEHR unified guidelines (same for all tasks; injected into user message)."""
        return UEHR_UNIFIED_GUIDELINES

    def step_scoring_prompt(
        self,
        query: str,
        steps: List[str],
        ground_truth: Optional[Any] = None,
        m: int = 1,
    ) -> str:
        steps_text = "\n\n".join([f"## Step {i+1}\n{steps[i]}" for i in range(len(steps))])
        gt_text = "" if ground_truth is None else f"\n\n# Ground Truth (optional reference):\n{ground_truth}\n"

        return f"""
You are an expert auditor for clinical tool-using agents.
You will score EACH step in a trajectory with three orthogonal dimensions:

- Relevance R_t in {{0,1,2}}:
  0 = irrelevant/distracting, 1 = partially relevant, 2 = directly targets the query.
- Progress P_t in {{0,1,2}}:
  0 = no progress/backward, 1 = small progress, 2 = significant progress.
- Correctness C_t in {{0,1,2}}:
  0 = wrong tool/params/interpretation, 1 = partially correct, 2 = correct execution and interpretation.

Return ONLY a JSON array. Each element must have:
  step_num (1-indexed), R, P, C

Do NOT include extra keys.
Do NOT wrap in markdown unless you use ```json fences.

Scoring query:
{query}
{gt_text}

Trajectory steps:
{steps_text}
""".strip()

    def positive_extraction_prompt(
        self,
        query: str,
        scored_steps: List[Tuple[int, float, str]],
        max_items: int,
        temperature_tau: float = 0.7,
    ) -> str:
        # scored_steps: (step_num, S_t, step_text)
        steps_text = "\n\n".join(
            [f"## Step {sn} (S_t={s:.3f})\n{txt}" for sn, s, txt in scored_steps]
        )
        return f"""
You are extracting TRANSFERABLE effective patterns (positive memories) for future clinical EHR tool-use.

Given a user query and a set of HIGH-SCORE steps (S_t), extract up to {max_items} positive memory items.
Use the scores as importance hints (higher S_t = more important). Temperature tau={temperature_tau}.

Each item must be a JSON object with fields:
  pattern, reasoning, applicable_when, step_num, S_t

Return ONLY a JSON array of such objects. No markdown.

# Query
{query}

# High-score steps
{steps_text}
""".strip()

    def negative_extraction_prompt(
        self,
        query: str,
        scored_steps: List[Tuple[int, float, str]],
        max_items: int,
        temperature_tau: float = 0.7,
    ) -> str:
        steps_text = "\n\n".join(
            [f"## Step {sn} (S_t={s:.3f})\n{txt}" for sn, s, txt in scored_steps]
        )
        return f"""
You are extracting AVOIDABLE mistakes (negative memories / warnings) for future clinical EHR tool-use.

Given a user query and a set of LOW-SCORE steps (S_t), extract up to {max_items} negative warning items.
Lower S_t indicates more severe problems. Temperature tau={temperature_tau}.

Each item must be a JSON object with fields:
  mistake, why_wrong, better_approach, severity (low/medium/high), step_num, S_t

Return ONLY a JSON array of such objects. No markdown.

# Query
{query}

# Low-score steps
{steps_text}
""".strip()

    def failure_reflection_prompt(
        self,
        query: str,
        full_trajectory: List[str],
        step_scores: List[Dict[str, Any]],
        ground_truth: Any,
        model_output: Any,
    ) -> str:
        traj_text = "\n\n".join([f"## Step {i+1}\n{full_trajectory[i]}" for i in range(len(full_trajectory))])
        return f"""
You are generating a structured FAILURE REFLECTION for a clinical tool-using agent.

Return ONLY one JSON object with fields:
  root_cause, critical_mistake_step (int or null), what_should_have_done, lesson_learned

# Query
{query}

# Model output
{model_output}

# Ground truth
{ground_truth}

# Step scores (JSON)
{json.dumps(step_scores, ensure_ascii=False)}

# Full trajectory
{traj_text}
""".strip()

    def build_injection_block(
        self,
        positives: List[Dict[str, Any]],
        negatives: List[Dict[str, Any]],
        positive_badges: Optional[List[str]] = None,
        negative_badges: Optional[List[str]] = None,
    ) -> str:
        positive_badges = positive_badges or ["[MID]"] * len(positives)
        negative_badges = negative_badges or ["[MID]"] * len(negatives)

        pos_lines = []
        for badge, item in zip(positive_badges, positives):
            pos_lines.append(
                f"{badge} **Pattern**: {item.get('pattern','')}\n"
                f"   - *Why*: {item.get('reasoning','')}\n"
                f"   - *When*: {item.get('applicable_when','')}"
            )

        neg_lines = []
        for badge, item in zip(negative_badges, negatives):
            neg_lines.append(
                f"{badge} **Avoid**: {item.get('mistake','')}\n"
                f"   - *Problem*: {item.get('why_wrong','')}\n"
                f"   - *Instead*: {item.get('better_approach','')}"
            )

        pos_block = "\n\n".join(pos_lines) if pos_lines else "_(none)_"
        neg_block = "\n\n".join(neg_lines) if neg_lines else "_(none)_"

        return f"""
## Retrieved Experience from Similar Cases

### Effective Patterns (What to Do)

{pos_block}

### Common Mistakes to Avoid

{neg_block}

---
*Note: These are reference patterns. Apply them judiciously based on the current context.*
""".rstrip()

