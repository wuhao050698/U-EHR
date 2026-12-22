"""Offline tests of the U-EHR formulas on synthetic data. No model, server or patient data needed.
Run: python -m unittest discover -s tests"""
import json, math, pathlib, sys, tempfile, unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from uehr import prompts  # noqa: E402
from uehr.consolidator import UEHRConsolidator  # noqa: E402
from uehr.extractor_dual import UEHRDualExtractor  # noqa: E402
from uehr.models import NegativeMemoryItem, PositiveMemoryItem, StepScore, UEHRMemoryEntry  # noqa: E402
from uehr.retriever_ucb import UCBRetriever  # noqa: E402
from uehr.step_scorer import StepScorer  # noqa: E402


class FakeLLM:
    def __init__(self, reply): self.reply, self.prompts = reply, []
    def run(self, messages, **kwargs):
        self.prompts.append(messages[0]["content"])
        return {"output": self.reply}


def entry(i, emb, scores=(1.0,), success=True, n_pos=1, n_neg=0, n=0, ns=0):
    return UEHRMemoryEntry(
        id=str(i), subject_id=i, timestamp="t", trajectory="", success=success,
        step_scores=[StepScore(step_num=k + 1, R=0, P=0, C=0, S=s) for k, s in enumerate(scores)],
        positive_items=[PositiveMemoryItem(pattern="p", reasoning="r", applicable_when="w")] * n_pos,
        negative_items=[NegativeMemoryItem(mistake="m", why_wrong="y", better_approach="b", severity="high")] * n_neg,
        reflection=None, n_retrieved=n, n_retrieved_success=ns, ehr_embedding=list(emb))


def retriever(**kw):
    r = UCBRetriever(embedding_model_path=None, embedding_device=0, **kw)
    r.embed_ehr = lambda ehr: ehr["q"]
    return r


class StepScoring(unittest.TestCase):
    def test_score_is_mean_of_three_dimensions_and_partition_uses_thresholds(self):
        reply = json.dumps([{"step_num": 1, "R": 2, "P": 2, "C": 1}, {"step_num": 2, "R": 1, "P": 0, "C": 0},
                            {"step_num": 3, "R": 1, "P": 1, "C": 1}, {"step_num": 4, "R": 9, "P": -3, "C": 2}])
        scorer = StepScorer(FakeLLM("```json\n" + reply + "\n```"), prompts.UEHRPromptGen())
        scores = scorer.score_steps("q", ["a", "b", "c", "d"])
        for s, want in zip(scores, (5 / 6, 1 / 6, 0.5, 4 / 6)): self.assertAlmostEqual(s.S, want)
        self.assertEqual(StepScorer.split_steps(scores, 0.7, 0.3), ([1], [2]))


class Extraction(unittest.TestCase):
    def test_incomplete_items_are_dropped_and_bad_json_is_tolerated(self):
        ok = {"pattern": "p", "reasoning": "r", "applicable_when": "w"}
        llm = FakeLLM(json.dumps([ok, {"pattern": "only"}]))
        self.assertEqual(len(UEHRDualExtractor(llm, prompts.UEHRPromptGen()).extract_positive("q", [(1, 0.9, "s")])), 1)
        self.assertEqual(UEHRDualExtractor(FakeLLM("not json"), prompts.UEHRPromptGen()).extract_negative("q", [(1, 0.1, "s")]), [])

    def test_no_llm_call_without_steps(self):
        llm = FakeLLM("[]"); self.assertEqual(UEHRDualExtractor(llm, prompts.UEHRPromptGen()).extract_positive("q", []), [])
        self.assertEqual(llm.prompts, [])


class Retrieval(unittest.TestCase):
    def test_quality_score(self):
        e = entry(1, [1, 0], scores=(1.0, 0.5), success=True, n_pos=3, n=4, ns=1)
        self.assertAlmostEqual(retriever().q_score(e), 0.4 * 0.75 + 0.2 + 0.2 * 3 / 4 + 0.2 * 1 / 4, places=6)
        self.assertAlmostEqual(retriever().q_score(entry(1, [1, 0], scores=(), success=False, n_pos=0)), 0.0)

    def test_ucb_formula(self):
        want = 0.7 * 0.8 + 0.3 * 0.5 + 1.414 * math.sqrt(math.log(10) / 3)
        self.assertAlmostEqual(retriever().ucb_score(sim=0.8, q=0.5, n_m=2, N=10), want)

    def test_dual_polarity_top_k(self):
        bank = [entry(1, [1, 0]), entry(2, [0, 1]), entry(3, [1, 0], success=False, n_neg=1), entry(4, [1, 0], success=False)]
        pos, neg = retriever().retrieve({"q": [1, 0]}, bank, 3, 2)
        self.assertEqual([e.id for *_, e in pos], ["1", "2"]); self.assertEqual([e.id for *_, e in neg], ["3"])
        self.assertEqual(retriever().retrieve({"q": [1, 0]}, bank, 3, 0)[1], [])

    def test_exploration_prefers_rarely_used_memory(self):
        bank = [entry(1, [1, 0], n=9, ns=9), entry(2, [0.9, 0.436], n=0)]
        self.assertEqual(retriever().retrieve({"q": [1, 0]}, bank, 1, 0)[0][0][2].id, "2")
        self.assertEqual(retriever(uehr_lambda=0, ucb_c=0).retrieve({"q": [1, 0]}, bank, 1, 0)[0][0][2].id, "1")

    def test_missing_embedding_model_is_an_error(self):
        with self.assertRaises(RuntimeError): UCBRetriever(embedding_model_path=None, embedding_device=0).embed_ehr({"table_list": ["x"]})


class Consolidation(unittest.TestCase):
    def test_statistics_survive_reload(self):
        with tempfile.TemporaryDirectory() as d:
            c = UEHRConsolidator(d, enable_logging=False)
            for e in (entry(1, [1, 0]), entry(2, [0, 1])): c.add_entry(e)
            c.update_retrieval_stats({"1"}, True); c.update_retrieval_stats({"1"}, False)
            again = UEHRConsolidator(d, enable_logging=False).get_all_entries()
            self.assertEqual([(e.n_retrieved, e.n_retrieved_success) for e in again], [(2, 1), (0, 0)])
            self.assertEqual(again[0].positive_items[0].pattern, "p")

    def test_unreadable_bank_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "memory_bank_uehr.json"; path.write_text("[{broken", encoding="utf-8")
            with self.assertRaises(ValueError): UEHRConsolidator(d, enable_logging=False)
            self.assertEqual(path.read_text(encoding="utf-8"), "[{broken")


if __name__ == "__main__":
    unittest.main()
