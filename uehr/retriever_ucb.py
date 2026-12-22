from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    from transformers import AutoModel, AutoTokenizer
except ImportError:
    torch = None
    AutoModel = None
    AutoTokenizer = None

from .models import UEHRMemoryEntry


def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    v1 = np.array(vec1, dtype=np.float32)
    v2 = np.array(vec2, dtype=np.float32)
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 == 0.0 or n2 == 0.0:
        return 0.0
    return float(np.dot(v1, v2) / (n1 * n2))


class UEHREmbedder:
    def __init__(self, embedding_model_path: Optional[str], embedding_device: int = 0):
        self.embedding_model_path = embedding_model_path
        self.embedding_device = embedding_device
        self.device = "cpu"
        self.tokenizer = None
        self.model = None

        if embedding_model_path and torch is not None and AutoModel is not None and AutoTokenizer is not None:
            self.device = f"cuda:{embedding_device}" if torch.cuda.is_available() else "cpu"
            self.tokenizer = AutoTokenizer.from_pretrained(embedding_model_path)
            self.model = AutoModel.from_pretrained(embedding_model_path).to(self.device)
            self.model.eval()

    def embed_text(self, text: str) -> List[float]:
        if not text:
            return [0.0] * 768
        if self.model is None or self.tokenizer is None:
            # Zero vectors would silently turn retrieval into a similarity-free ranking.
            raise RuntimeError("No embedding model loaded: check --retriever_path and the torch/transformers installation.")
        inputs = self.tokenizer(
            text,
            padding=True,
            truncation=True,
            return_tensors="pt",
            max_length=8192,
        ).to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
            emb = outputs.last_hidden_state[:, 0]
            emb = torch.nn.functional.normalize(emb, p=2, dim=1)
        return emb[0].detach().cpu().tolist()


class UCBRetriever:
    """
    U-EHR retrieval:
    UCB(m) = (1-λ)*Sim(q,m) + λ*Q(m) + c*sqrt(ln N/(n_m+1))
    """

    def __init__(
        self,
        embedding_model_path: Optional[str],
        embedding_device: int,
        uehr_lambda: float = 0.3,
        ucb_c: float = 1.414,
        gamma1: float = 0.4,
        gamma2: float = 0.2,
        gamma3: float = 0.2,
        gamma4: float = 0.2,
    ):
        self.embedder = UEHREmbedder(embedding_model_path, embedding_device)
        self.uehr_lambda = uehr_lambda
        self.ucb_c = ucb_c
        self.gamma1 = gamma1
        self.gamma2 = gamma2
        self.gamma3 = gamma3
        self.gamma4 = gamma4

    def embed_ehr(self, ehr_data: Dict[str, Any]) -> List[float]:
        # Keep consistent with existing code: embed table_list string
        table_list = ehr_data.get("table_list", [])
        text = str(table_list)
        return self.embedder.embed_text(text)

    def q_score(self, entry: UEHRMemoryEntry) -> float:
        # avg step score
        if entry.step_scores:
            avg_step = float(sum(s.S for s in entry.step_scores) / (len(entry.step_scores) + 1e-9))
        else:
            avg_step = 0.0
        success_ind = 1.0 if entry.success else 0.0
        pos_cnt = float(len(entry.positive_items))
        pos_term = pos_cnt / (pos_cnt + 1.0)
        if entry.n_retrieved > 0:
            hist = float(entry.n_retrieved_success / (entry.n_retrieved + 1e-9))
        else:
            hist = 0.0
        q = (
            self.gamma1 * avg_step
            + self.gamma2 * success_ind
            + self.gamma3 * pos_term
            + self.gamma4 * hist
        )
        return float(max(0.0, min(1.0, q)))

    @staticmethod
    def total_retrievals(entries: List[UEHRMemoryEntry]) -> int:
        return int(sum(int(e.n_retrieved) for e in entries))

    def ucb_score(self, sim: float, q: float, n_m: int, N: int) -> float:
        exploitation = (1.0 - self.uehr_lambda) * sim + self.uehr_lambda * q
        exploration = self.ucb_c * math.sqrt(max(0.0, math.log(max(1, N))) / (n_m + 1.0))
        return float(exploitation + exploration)

    def retrieve(
        self,
        ehr_data: Dict[str, Any],
        entries: List[UEHRMemoryEntry],
        k_pos: int,
        k_neg: int,
    ) -> Tuple[List[Tuple[float, float, UEHRMemoryEntry]], List[Tuple[float, float, UEHRMemoryEntry]]]:
        """
        Returns:
          positives: list of (ucb, q, entry)
          negatives: list of (ucb, q, entry)
        """
        if not entries:
            return [], []

        q_emb = self.embed_ehr(ehr_data)
        N = self.total_retrievals(entries) + 1  # avoid log(0)

        scored: List[Tuple[float, float, float, UEHRMemoryEntry]] = []  # (ucb, q, sim, entry)
        for e in entries:
            if e.ehr_embedding is None:
                # Cannot compute similarity without embedding; skip
                continue
            sim = cosine_similarity(q_emb, e.ehr_embedding)
            qv = self.q_score(e)
            ucb = self.ucb_score(sim=sim, q=qv, n_m=int(e.n_retrieved), N=N)
            scored.append((ucb, qv, sim, e))

        # positive candidates: successful entries
        pos_cands = [x for x in scored if x[3].success]
        pos_cands.sort(key=lambda t: t[0], reverse=True)

        # negative candidates: has negative items or reflection
        neg_cands = [x for x in scored if (x[3].negative_items and len(x[3].negative_items) > 0) or (x[3].reflection is not None)]
        neg_cands.sort(key=lambda t: t[0], reverse=True)

        pos = [(ucb, qv, e) for (ucb, qv, _sim, e) in pos_cands[:k_pos]]
        neg = [(ucb, qv, e) for (ucb, qv, _sim, e) in neg_cands[:k_neg]]
        return pos, neg

    @staticmethod
    def badge_from_q(q: float) -> str:
        if q > 0.7:
            return "[HIGH]"
        if q > 0.5:
            return "[MID]"
        return "[LOW]"

    @staticmethod
    def badge_from_severity(sev: str) -> str:
        sev = (sev or "").lower()
        if sev == "high":
            return "[HIGH]"
        if sev == "medium":
            return "[MID]"
        return "[LOW]"

