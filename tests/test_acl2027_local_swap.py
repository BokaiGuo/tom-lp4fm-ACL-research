import sys
from pathlib import Path
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from acl2027_local_swap import design, check
from analyze_acl2027_local_swap import classify, summarize
from audit_acl2027_local_swap_pairs import edge


def test_truth_change_is_not_a_string_flip():
    a=("red",{"gold":"red"})
    b=("blue",{"gold":"blue"})
    assert edge(a,b,True)=="both_correct"
    assert edge(("blue",a[1]),("red",b[1]),True)=="both_old"
    assert edge(a,("green",b[1]),True)=="changed_other"
    assert edge(a,(None,b[1]),True)=="unknown"
    assert edge(a,a,False)=="both_correct"
    with pytest.raises(ValueError):
        edge(a,b,False)


def test_local_swap_contract():
    rows=list(design())
    check(rows)
    p,y=rows[6]
    rows[6]=(dict(p,prompt=p["prompt"]+" Extra."),y)
    with pytest.raises(ValueError,match="nonlocal"):
        check(rows)
    with pytest.raises(ValueError):
        check(rows[:-1])


@pytest.mark.parametrize("rule",["first","last","gold","oldest","fixed","unknown"])
def test_complete_strategies(rule):
    scores={}
    for p,y in design():
        v=dict(first=y["first"],last=y["last"],gold=y["gold"],
               oldest=y["first"] if y["gold"]==y["last"] else y["last"],
               fixed="white",unknown=None)[rule]
        scores[p["row_id"]]=(v,y)
    report=summarize(scores,"file")
    assert report["rules"]=={rule:36}
    if rule=="gold":
        assert report["counts"]["aligned_joint"]==report["counts"]["conflict_joint"]==72
        assert report["changes"]["time"]=={"target":72}
        assert report["changes"]["both"]=={"neither":72}
    if rule in ("first","last"):
        assert report["changes"]["both"]=={"target":72}
        assert report["changes"]["time"]=={"neither":72}
    if rule=="unknown":
        assert report["changes"]["id"]=={"unknown":72}
        assert report["counts"]["stable_peer"]==0
