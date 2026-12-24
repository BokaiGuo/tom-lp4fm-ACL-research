import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import acl2027_time_owner_transfer as exp
from analyze_acl2027_time_owner_transfer import replay_item
from acl2027_paired_display import reverse


def test_labels_follow_timestamps_not_mention_order():
    rows=exp.build()
    exp.validate(rows)
    assert len(rows)==384
    for x in rows:
        y=reverse(x["prompt"])
        assert reverse(y)==x["prompt"]
        assert replay_item(x)==replay_item(dict(x,prompt=y))==x["colors"]
    assert sum(x["reverse"] for x in rows)==192


def test_reject_drift_and_missing():
    rows=exp.build()
    with pytest.raises(ValueError):
        exp.validate(rows[:-1])
    with pytest.raises(ValueError):
        exp.validate(rows[:-1]+[rows[0]])
    rows[0]["prompt"]+=" extra"
    with pytest.raises(ValueError):
        exp.validate(rows)
