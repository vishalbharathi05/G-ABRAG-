import numpy as np

from gabrag.signals import (declarative, exact_in_evidence, g_lex, hand_weighted_confidence,
                            s1_token_probability, s2_cosine, s2_star, s3_score_variance)

EVIDENCE = [
    "Shirley Temple Black was an American actress, singer, dancer and diplomat. "
    "She served as Chief of Protocol of the United States from 1976 to 1977.",
    "Kiss and Tell is a 1945 American comedy film starring Shirley Temple as Corliss Archer.",
]


class _FakeEmbedder:
    """Deterministic bag-of-characters embedder (enough to compare two implementations)."""

    def encode(self, texts, normalize_embeddings=True, **_):
        out = []
        for t in texts:
            v = np.zeros(64)
            for ch in t.lower():
                v[ord(ch) % 64] += 1.0
            out.append(v / (np.linalg.norm(v) + 1e-9))
        return np.array(out)


# ---- the re-implemented original signals equal the untouched baseline code ----
def test_original_signals_match_baseline(baseline_confidence):
    b = baseline_confidence
    lp = [np.log(0.95), np.log(0.4), np.log(0.7)]
    assert s1_token_probability(lp) == b.token_probability_confidence(lp)
    assert s1_token_probability([]) == b.token_probability_confidence([]) == 0.0
    for scores in ([0.9, 0.1, 0.85, 0.2], [3.2, -1.0, 0.5], [1.0], [], [2.0, 2.0, 2.0]):
        assert s3_score_variance(scores) == b.retrieval_score_variance(scores)
    emb = _FakeEmbedder()
    assert abs(s2_cosine("Chief of Protocol", EVIDENCE, emb)
               - b.evidence_answer_consistency("Chief of Protocol", EVIDENCE, emb)) < 1e-12
    assert s2_cosine("x", [], emb) == b.evidence_answer_consistency("x", [], emb) == 0.0
    # the combination is the reward form used for the paper's final results
    conf, _ = b.combined_confidence(lp, "Chief of Protocol", EVIDENCE, [0.9, 0.1], emb, 0.7, 0.05, 0.25)
    ours = hand_weighted_confidence(s1_token_probability(lp), s2_cosine("Chief of Protocol", EVIDENCE, emb),
                                    s3_score_variance([0.9, 0.1]))
    assert abs(conf - ours) < 1e-12


# ---- lexical grounding ----
def test_glex_verbatim_answer():
    assert g_lex("Chief of Protocol", EVIDENCE) == 1.0
    assert exact_in_evidence("Chief of Protocol", EVIDENCE) is True
    assert g_lex("the chief of protocol.", EVIDENCE) == 1.0      # normalisation
    assert exact_in_evidence("The Chief of Protocol.", EVIDENCE) is True


def test_glex_unrelated_answer_is_low():
    assert g_lex("Secretary of Agriculture", EVIDENCE) < 0.5
    assert exact_in_evidence("Secretary of Agriculture", EVIDENCE) is False
    assert g_lex("unknown", EVIDENCE) == 0.0


def test_glex_partial_and_one_token():
    assert g_lex("1945", EVIDENCE) == 1.0                         # 1-token answer works
    assert exact_in_evidence("1945", EVIDENCE) is True
    partial = g_lex("Chief of Staff", EVIDENCE)                   # 2 of 3 tokens in a 3-token window
    assert abs(partial - 2 / 3) < 1e-9
    assert exact_in_evidence("Chief of Staff", EVIDENCE) is False


def test_glex_window_is_local_not_bag_of_passage():
    # all answer tokens occur in the passage, but far apart -> must NOT score 1
    passage = ["protocol " + "filler " * 30 + "chief " + "filler " * 30 + "of"]
    assert g_lex("chief of protocol", passage) < 0.5


def test_glex_reordered_tokens_within_window():
    assert g_lex("Protocol Chief", ["he was chief of protocol in 1976"]) == 0.8   # window of 3, 2 overlap


def test_empty_inputs_do_not_crash():
    assert g_lex("anything", []) == 0.0
    assert g_lex("", EVIDENCE) == 0.0
    assert g_lex("the", EVIDENCE) == 0.0                          # empty after normalisation
    assert exact_in_evidence("anything", []) is False
    assert exact_in_evidence("", EVIDENCE) is False
    assert s3_score_variance([]) == 0.0


def test_s2_star_is_the_mean():
    assert s2_star(1.0, 0.0) == 0.5
    assert s2_star(0.2, 0.6) == 0.4


def test_declarative_template():
    assert declarative("Who wrote Hamlet?", "Shakespeare") == \
        "The answer to the question 'Who wrote Hamlet?' is Shakespeare."


# ---- NLI grounding (real model) ----
def test_nli_entail_vs_contradict(nli):
    premise = ["Paris is the capital and most populous city of France."]
    ent = nli.probs(premise, ["Paris is the capital of France."])[0]
    con = nli.probs(premise, ["Paris is not the capital of France."])[0]
    assert ent[1] > 0.9 and con[1] < 0.1          # P(entailment)
    assert con[0] > 0.9                            # P(contradiction)
    assert abs(sum(ent) - 1.0) < 1e-3


def test_gnli_supported_vs_unsupported(nli):
    q = "What government position was held by Shirley Temple?"
    good = nli.g_nli(q, "Chief of Protocol", EVIDENCE)
    bad = nli.g_nli(q, "Secretary of Agriculture", EVIDENCE)
    assert good["g_nli"] > bad["g_nli"]
    # the unsupported answer is flagged as a contradiction by the best passage
    assert bad["nli_contra_at_argmax"] > 0.9 > good["nli_contra_at_argmax"]


def test_template_hypothesis_is_weaker_than_a_natural_declarative(nli):
    """Documents a limitation reported in the paper: the meta-statement template
    ('The answer to the question ... is X.') is mostly judged NEUTRAL by the small NLI
    model even when a natural declarative of the same fact is clearly entailed."""
    q = "What government position was held by Shirley Temple?"
    template = nli.g_nli(q, "Chief of Protocol", EVIDENCE)["g_nli"]
    natural = nli.probs(EVIDENCE[:1], ["Shirley Temple held the government position of Chief of Protocol."])[0][1]
    assert natural > 0.9 and template < natural


def test_answer_length_and_abstention():
    from gabrag.signals import answer_length, is_abstention
    assert answer_length("The Chief of Protocol.") == 3
    assert is_abstention("Unknown.") and is_abstention("unknown\n\nThe evidence does not say")
    assert not is_abstention("Chief of Protocol")


def test_gnli_empty_and_one_token(nli):
    assert nli.g_nli("q?", "x", [])["g_nli"] == 0.0
    assert nli.g_nli("q?", "  ", EVIDENCE)["g_nli"] == 0.0
    r = nli.g_nli("In what year was the film Kiss and Tell released?", "1945", EVIDENCE)
    assert 0.0 <= r["g_nli"] <= 1.0 and r["nli_argmax"] in (0, 1)


def test_nli_cache_roundtrip(nli):
    before = nli.pairs_computed
    a = nli.probs(["The sky is blue."], ["The sky has a colour."])
    mid = nli.pairs_computed
    b = nli.probs(["The sky is blue."], ["The sky has a colour."])
    assert a == b and mid == before + 1 and nli.pairs_computed == mid   # second call is a cache hit


def test_nli_long_premise_is_truncated(nli):
    long_premise = "Paris is the capital of France. " + "This sentence is filler. " * 400
    p = nli.probs([long_premise], ["Paris is the capital of France."])[0]
    assert p[1] > 0.5
