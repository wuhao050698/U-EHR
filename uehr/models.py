from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional


@dataclass
class StepScore:
    step_num: int
    R: int  # 0/1/2
    P: int  # 0/1/2
    C: int  # 0/1/2
    S: float  # [0,1]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StepScore":
        return cls(**data)


@dataclass
class PositiveMemoryItem:
    pattern: str
    reasoning: str
    applicable_when: str
    step_num: Optional[int] = None
    S_t: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PositiveMemoryItem":
        return cls(**data)


@dataclass
class NegativeMemoryItem:
    mistake: str
    why_wrong: str
    better_approach: str
    severity: str  # low/medium/high
    step_num: Optional[int] = None
    S_t: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "NegativeMemoryItem":
        return cls(**data)


@dataclass
class FailureReflection:
    root_cause: str
    critical_mistake_step: Optional[int]
    what_should_have_done: str
    lesson_learned: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FailureReflection":
        return cls(**data)


@dataclass
class UEHRMemoryEntry:
    id: str
    subject_id: int
    timestamp: str
    trajectory: str
    success: bool

    step_scores: List[StepScore]
    positive_items: List[PositiveMemoryItem]
    negative_items: List[NegativeMemoryItem]
    reflection: Optional[FailureReflection] = None

    # retrieval statistics
    n_retrieved: int = 0
    n_retrieved_success: int = 0

    # metadata / compatibility
    ground_truth: Optional[Any] = None
    model_output: Optional[Any] = None
    steps_taken: Optional[int] = None

    # retrieval embedding (cosine similarity)
    ehr_embedding: Optional[List[float]] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["step_scores"] = [s.to_dict() for s in self.step_scores]
        d["positive_items"] = [p.to_dict() for p in self.positive_items]
        d["negative_items"] = [n.to_dict() for n in self.negative_items]
        d["reflection"] = self.reflection.to_dict() if self.reflection else None
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "UEHRMemoryEntry":
        data = dict(data)
        data["step_scores"] = [StepScore.from_dict(x) for x in (data.get("step_scores") or [])]
        data["positive_items"] = [PositiveMemoryItem.from_dict(x) for x in (data.get("positive_items") or [])]
        data["negative_items"] = [NegativeMemoryItem.from_dict(x) for x in (data.get("negative_items") or [])]
        if data.get("reflection") is not None:
            data["reflection"] = FailureReflection.from_dict(data["reflection"])
        return cls(**data)

