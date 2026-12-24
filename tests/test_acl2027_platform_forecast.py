import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import acl2027_platform_forecast as f
from analyze_acl2027_platform_forecast import loss


def test_pair_integrity():
    items = list(f.build())
    f.validate(items)
    with pytest.raises(ValueError, match="identity"):
        f.validate(items[::-1])
    items[0][1]["gold"] = items[1][1]["gold"]
    with pytest.raises(ValueError, match="timeline mismatch"):
        f.validate(items)


def test_wrong_answer_denominator():
    probs = {"a": .5, "b": .2, "c": .3}
    assert math.isnan(loss(probs, "a", "a", True))
    assert math.isnan(loss(probs, None, "a", True))
    assert loss(probs, "b", "a", True) == pytest.approx(-math.log(.4))
    assert loss(probs, "b", "a", False) == pytest.approx(-math.log(.2))


def test_frozen_forecast_without_target_answers():
    _, items = f.verified()
    forecast = f.predict(items, {m: f.calibration(m) for m in f.MODELS})
    assert forecast == json.loads((f.OUT / "forecast.json").read_text())
    for row in forecast["pred"].values():
        for model in row.values():
            for probs in model.values():
                assert len(probs) == 6 and min(probs.values()) > 0
                assert sum(probs.values()) == pytest.approx(1)
    for target, n in [("single", 240), ("joint", 120)]:
        for policy in forecast["policy"][target].values():
            assert len(policy["choose"]) == n
            assert set(policy["choose"]) <= set(f.MODELS)
            for m in f.MODELS:
                ids = policy["screen"][m]
                assert len(ids) == len(set(ids)) == n // 5
                assert set(ids) <= set(range(n))
