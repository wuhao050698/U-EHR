from __future__ import annotations

import json
import os
import uuid
from datetime import datetime
from typing import Any, List, Optional, Set

from .models import UEHRMemoryEntry


class UEHRConsolidator:
    """
    Persistent storage for U-EHR memory bank.

    - memory_bank_uehr.json: list of UEHRMemoryEntry
    """

    def __init__(self, memory_cache_path: str, enable_logging: bool = True):
        self.memory_cache_path = memory_cache_path
        self.enable_logging = enable_logging
        os.makedirs(self.memory_cache_path, exist_ok=True)

        self.bank_path = os.path.join(self.memory_cache_path, "memory_bank_uehr.json")
        self.memory_bank: List[UEHRMemoryEntry] = []
        self.load()

    def load(self) -> None:
        if os.path.exists(self.bank_path):
            # Let read errors propagate: continuing with an empty bank would overwrite this file.
            with open(self.bank_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.memory_bank = [UEHRMemoryEntry.from_dict(x) for x in (data or [])]
            if self.enable_logging:
                print(f"[UEHRConsolidator] Loaded {len(self.memory_bank)} entries from {self.bank_path}")
        else:
            self.memory_bank = []

    def save(self) -> None:
        data = [e.to_dict() for e in self.memory_bank]
        with open(self.bank_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        if self.enable_logging:
            print(f"[UEHRConsolidator] Saved {len(self.memory_bank)} entries to {self.bank_path}")

    def get_all_entries(self) -> List[UEHRMemoryEntry]:
        return list(self.memory_bank)

    def add_entry(self, entry: UEHRMemoryEntry) -> str:
        self.memory_bank.append(entry)
        self.save()
        return entry.id

    def build_entry(
        self,
        subject_id: int,
        timestamp: str,
        trajectory: str,
        success: bool,
        step_scores,
        positive_items,
        negative_items,
        reflection=None,
        ground_truth: Optional[Any] = None,
        model_output: Optional[Any] = None,
        steps_taken: Optional[int] = None,
        ehr_embedding: Optional[List[float]] = None,
    ) -> UEHRMemoryEntry:
        entry_id = str(uuid.uuid4())
        ts = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return UEHRMemoryEntry(
            id=entry_id,
            subject_id=int(subject_id),
            timestamp=str(ts),
            trajectory=str(trajectory),
            success=bool(success),
            step_scores=step_scores,
            positive_items=positive_items,
            negative_items=negative_items,
            reflection=reflection,
            n_retrieved=0,
            n_retrieved_success=0,
            ground_truth=ground_truth,
            model_output=model_output,
            steps_taken=steps_taken,
            ehr_embedding=ehr_embedding,
        )

    def update_retrieval_stats(self, used_entry_ids: Set[str], current_task_success: bool) -> None:
        if not used_entry_ids:
            return
        for e in self.memory_bank:
            if e.id in used_entry_ids:
                e.n_retrieved = int(e.n_retrieved or 0) + 1
                if current_task_success:
                    e.n_retrieved_success = int(e.n_retrieved_success or 0) + 1
        self.save()

