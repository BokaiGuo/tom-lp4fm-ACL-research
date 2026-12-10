import numpy as np

from scripts.build_stage70_llama_multitoken_audit import (
    bootstrap_mean,
    classify,
    two_sided_sign_flip_p,
)


def test_classify_detects_binary_correct_typed_wrong_source():
    result = classify(
        {
            "belief_logprob": "-1.0",
            "reality_logprob": "-2.0",
            "other_agent_logprob": "-0.5",
            "object_distractor_logprob": "-3.0",
        }
    )
    assert result == {"binary": 1, "typed": 0, "hidden": 1}


def test_bootstrap_mean_is_reproducible():
    values = np.asarray([0.0, 0.5, 1.0])
    first = bootstrap_mean(values, np.random.default_rng(7001), 1000)
    second = bootstrap_mean(values, np.random.default_rng(7001), 1000)
    assert first == second


def test_two_sided_sign_flip_detects_large_shared_direction():
    values = np.ones(20)
    p_value = two_sided_sign_flip_p(values, np.random.default_rng(7001), 10000)
    assert p_value < 0.01
