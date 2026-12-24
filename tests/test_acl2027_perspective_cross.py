import sys
from pathlib import Path
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import analyze_acl2027_perspective_cross as a
from patch_acl2027_perspective_cross import pairs


def test_cross_contract():
    p,l=a.design.prepare()
    assert len(p)==1056 and all(set(row)=={"row_id","prompt"} for row in p)
    y={r["row_id"]:r for r in l}
    assert len(list(pairs()))==132
    for _,kind,x,z in pairs():
        assert (y[x]["gold"]==y[z]["gold"])==kind.startswith("stable")
        if kind=="remap":
            assert y[x]["source"]==y[z]["source"]
            assert all(y[x]["table"][i]!=y[z]["table"][i] for i in a.design.IDS)


@pytest.mark.parametrize("name",["yes","no","first","second","F","J","truth","reverse","rank","fixed_X","ignore_neg"])
def test_strategies(name):
    scores={}
    for r in a.design.prepare()[1]:
        if r["stage"]!="verify":
            continue
        true=1 if r["truth"] else -1
        order=1 if r["order"]=="AB" else -1
        f=1 if r["role"]=="F" else -1
        m=dict(yes=1,no=-1,first=order,second=-order,F=f,J=-f,truth=true,
               reverse=-true,rank=2+true,fixed_X=f*(-1 if r["neg"] else 1),
               ignore_neg=true*(-1 if r["neg"] else 1))[name]
        scores[r["row_id"]]={"logp":[-5+m*order,-5]}
    report=a.verify(scores)
    for n in (0,1):
        result=report[f"access:1:{n}"]
        sign={"truth":1,"rank":1,"reverse":-1,"ignore_neg":1-2*n}.get(name,0)
        assert result["swap"]==2*sign
        assert report[f"access:3:{n}"]["swap"]==0
        if name=="rank":
            assert result["ordered"]==result["same_sign"]==12
        if name in ("first","second"):
            assert result["order_flip"]==24 and result["tie"]==12


def test_reject_missing_duplicates_and_nan():
    r={"row_id":"x","logp":[-1,-2]}
    l=[{"row_id":"x","stage":"verify"}]
    for rows in ([],[r,r],[dict(r,logp=[float("nan"),0])]):
        with pytest.raises(ValueError):
            a.validate(rows,l)
    assert a.parse("set","M, K")==["K","M"]
    assert a.parse("set","K, K") is None
    assert a.parse("direct","red or blue") is None
    assert a.pair("unknown","right")=="unknown"
