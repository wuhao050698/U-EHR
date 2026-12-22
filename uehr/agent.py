from __future__ import annotations

from typing import Any, Dict, List, Optional, Set

from agentlite.agents.MCPRetroSumAgent import MCPRetroSumAgent
from agentlite.commons import TaskPackage

from .agentehr import ToolCallFormat
from .consolidator import UEHRConsolidator
from .extractor_dual import UEHRDualExtractor
from .prompts import UEHRPromptGen
from .retriever_ucb import UCBRetriever
from .step_scorer import StepScorer


class MCPUEHRAgent(ToolCallFormat, MCPRetroSumAgent):
    """
    U-EHR agent.

    Based on MCPRetroSumAgent execution skeleton, but replaces:
    - Retrieval: UCB-style dual-polarity retrieval (positive/negative)
    - Post-hoc: Step-level scoring -> dual-polarity extraction -> consolidation
    - Stats: update retrieval counts for used memories
    """

    def __init__(self, *args, **kwargs):
        # U-EHR keeps its own memory bank, so RetroSum's memory stays off.
        super().__init__(*args, **{**kwargs, "memory_cache_path": None})
        self.memory_cache_path = kwargs.get("memory_cache_path")

        # U-EHR hyperparams from UEHRConfig (run.py)
        self.uehr_top_k_positive = kwargs.get("uehr_top_k_positive", 3)
        self.uehr_top_k_negative = kwargs.get("uehr_top_k_negative", 2)
        self.uehr_lambda = kwargs.get("uehr_lambda", 0.3)
        self.uehr_ucb_c = kwargs.get("uehr_ucb_c", 1.414)
        self.uehr_gamma1 = kwargs.get("uehr_gamma1", 0.4)
        self.uehr_gamma2 = kwargs.get("uehr_gamma2", 0.2)
        self.uehr_gamma3 = kwargs.get("uehr_gamma3", 0.2)
        self.uehr_gamma4 = kwargs.get("uehr_gamma4", 0.2)

        self.uehr_theta_high = kwargs.get("uehr_theta_high", 0.7)
        self.uehr_theta_low = kwargs.get("uehr_theta_low", 0.3)
        self.uehr_step_alpha = kwargs.get("uehr_step_alpha", 0.7)
        self.uehr_step_m = kwargs.get("uehr_step_m", 1)
        self.uehr_consistency_beta = kwargs.get("uehr_consistency_beta", 3.0)
        self.uehr_weight_temperature = kwargs.get("uehr_weight_temperature", 0.7)
        self.uehr_success_f1_threshold = kwargs.get("uehr_success_f1_threshold", 0.2)

        self.uehr_prompt = UEHRPromptGen()

        # runtime cache of which memory entries were used for this task
        self._used_memory_entry_ids: Set[str] = set()

        # U-EHR components enabled only when a memory_cache_path is provided
        self.uehr_consolidator: Optional[UEHRConsolidator] = None
        self.uehr_retriever: Optional[UCBRetriever] = None

        if self.memory_cache_path:
            self.uehr_consolidator = UEHRConsolidator(self.memory_cache_path, enable_logging=True)
            self.uehr_retriever = UCBRetriever(
                embedding_model_path=kwargs.get("retriever_path", None),
                embedding_device=kwargs.get("retriever_device", 0),
                uehr_lambda=self.uehr_lambda,
                ucb_c=self.uehr_ucb_c,
                gamma1=self.uehr_gamma1,
                gamma2=self.uehr_gamma2,
                gamma3=self.uehr_gamma3,
                gamma4=self.uehr_gamma4,
            )

        self.step_scorer = StepScorer(
            llm=self.llm,
            prompt_gen=self.uehr_prompt,
            alpha=self.uehr_step_alpha,
            m=self.uehr_step_m,
            beta=self.uehr_consistency_beta,
        )
        self.dual_extractor = UEHRDualExtractor(
            llm=self.llm,
            prompt_gen=self.uehr_prompt,
            max_positive=self.uehr_prompt.max_positive_items,
            max_negative=self.uehr_prompt.max_negative_items,
        )

    async def execute(self, task: TaskPackage):
        query = task.instruction
        subject_id = task.subject_id
        timestamp = task.timestamp

        # Phase 0: get EHR data for retrieval embedding
        ehr_data = await self.get_ehr_data(task)

        # UEHR task-specific guidelines (inject first so order is: instruction + guidelines + injection)
        guidelines = self.uehr_prompt.get_task_guidelines(getattr(task, "task", "") or "")
        if guidelines:
            self.messages[0]["content"] += "\n\n" + guidelines

        # Phase 1: Retrieve & Inject (dual-polarity + UCB)
        self._used_memory_entry_ids = set()
        positives_for_inject: List[Dict[str, Any]] = []
        negatives_for_inject: List[Dict[str, Any]] = []
        pos_badges: List[str] = []
        neg_badges: List[str] = []

        if self.memory_cache_path and self.uehr_consolidator and self.uehr_retriever:
            bank = self.uehr_consolidator.get_all_entries()
            pos_scored, neg_scored = self.uehr_retriever.retrieve(
                ehr_data=ehr_data,
                entries=bank,
                k_pos=int(self.uehr_top_k_positive),
                k_neg=int(self.uehr_top_k_negative),
            )

            # Flatten items for injection
            for ucb, qv, entry in pos_scored:
                self._used_memory_entry_ids.add(entry.id)
                badge = self.uehr_retriever.badge_from_q(qv)
                # inject a few positive items from this entry
                for it in (entry.positive_items or [])[:2]:
                    positives_for_inject.append(
                        {
                            "pattern": it.pattern,
                            "reasoning": it.reasoning,
                            "applicable_when": it.applicable_when,
                        }
                    )
                    pos_badges.append(badge)

            for ucb, qv, entry in neg_scored:
                self._used_memory_entry_ids.add(entry.id)
                # use severity badge per item if possible
                for it in (entry.negative_items or [])[:2]:
                    badge = self.uehr_retriever.badge_from_severity(it.severity)
                    negatives_for_inject.append(
                        {
                            "mistake": it.mistake,
                            "why_wrong": it.why_wrong,
                            "better_approach": it.better_approach,
                        }
                    )
                    neg_badges.append(badge)

            if positives_for_inject or negatives_for_inject:
                injection = self.uehr_prompt.build_injection_block(
                    positives=positives_for_inject,
                    negatives=negatives_for_inject,
                    positive_badges=pos_badges,
                    negative_badges=neg_badges,
                )
                # Inject into first user message
                self.messages[0]["content"] += "\n\n" + injection

        # Phase 2: ReAct execution (reuse MCPRetroSumAgent.react)
        full_trajectory, summarized_trajectory = await self.react(task)

        # Determine success (task-level)
        score, _pred = self.f1_score(task.answer, task.ground_truth)
        success = bool(score.get("f1_score", 0.0) >= float(self.uehr_success_f1_threshold))

        # Phase 3: Step-level scoring (post-hoc)
        step_scores = self.step_scorer.score_steps(
            query=query,
            steps=full_trajectory,
            ground_truth=task.ground_truth,
        )
        high_steps, low_steps = self.step_scorer.split_steps(
            step_scores,
            theta_high=float(self.uehr_theta_high),
            theta_low=float(self.uehr_theta_low),
        )
        step_scores_json = self.step_scorer.to_jsonable(step_scores)

        # Build scored step subsets for extraction
        step_text_by_num = {i + 1: full_trajectory[i] for i in range(len(full_trajectory))}
        high_scored = [(sn, step_scores[sn - 1].S, step_text_by_num.get(sn, "")) for sn in high_steps if sn in step_text_by_num]
        low_scored = [(sn, step_scores[sn - 1].S, step_text_by_num.get(sn, "")) for sn in low_steps if sn in step_text_by_num]

        # Phase 4: Dual-polarity extraction + failure reflection
        positive_items = self.dual_extractor.extract_positive(
            query=query,
            scored_steps=high_scored,
            temperature_tau=float(self.uehr_weight_temperature),
        )
        negative_items = self.dual_extractor.extract_negative(
            query=query,
            scored_steps=low_scored,
            temperature_tau=float(self.uehr_weight_temperature),
        )
        reflection = None
        if not success:
            reflection = self.dual_extractor.reflect_failure(
                query=query,
                full_trajectory=full_trajectory,
                step_scores_json=step_scores_json,
                ground_truth=task.ground_truth,
                model_output=task.answer,
            )

        # Phase 5: Consolidation + retrieval stat updates
        if self.update_memory and self.memory_cache_path and self.uehr_consolidator and self.uehr_retriever:
            ehr_embedding = self.uehr_retriever.embed_ehr(ehr_data)
            entry = self.uehr_consolidator.build_entry(
                subject_id=subject_id,
                timestamp=timestamp,
                trajectory=summarized_trajectory if summarized_trajectory is not None else "\n".join(full_trajectory),
                success=success,
                step_scores=step_scores,
                positive_items=positive_items,
                negative_items=negative_items,
                reflection=reflection,
                ground_truth=task.ground_truth,
                model_output=task.answer,
                steps_taken=len(full_trajectory),
                ehr_embedding=ehr_embedding,
            )
            self.uehr_consolidator.add_entry(entry)

            # Update stats for retrieved entries used in prompt injection
            self.uehr_consolidator.update_retrieval_stats(
                used_entry_ids=self._used_memory_entry_ids,
                current_task_success=success,
            )

