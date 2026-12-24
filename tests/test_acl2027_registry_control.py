import sys
from pathlib import Path
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import acl2027_registry_control as reg
from analyze_acl2027_registry_control import predictions,diagnostic_vote,first_line


def test_sensitivity_only_recovers_complete_lines():
    assert first_line("Blue\n\nExplanation: red")=="blue"
    assert first_line("blue") is None
    assert first_line("red or blue\n") is None
    assert first_line("Explanation:\nblue\n") is None


@pytest.fixture(scope="module")
def group():
    return {p["row_id"]:(p,y) for p,y in reg.files()}


def test_matched_design(group):
    assert len(group)==1008
    for k,(p,y) in group.items():
        assert set(p)=={"row_id","prompt"}
        ref,base=group[k.rsplit("|",1)[0]+"|person"]
        if k.endswith("|registry"):
            assert ref["prompt"].splitlines()[1:7]==p["prompt"].splitlines()[1:7]
        if not k.endswith("|recolor"):
            assert y["values"]==base["values"]
        else:
            assert all(u!=v for u,v in zip(y["values"],base["values"]))


@pytest.mark.parametrize("arm,rival",[("rename","identifier"),("recolor","color"),("reorder","position")])
def test_rivals_disagree_for_every_possible_answer(group,arm,rival):
    for k,(_,y) in group.items():
        if not k.endswith("|"+arm):
            continue
        ref=group[k.rsplit("|",1)[0]+"|person"][1]
        for anchor in reg.d.COLORS:
            choices=predictions(anchor,ref,y)
            assert diagnostic_vote(arm,anchor,ref,y,choices["message"])=="message"
            assert diagnostic_vote(arm,anchor,ref,y,choices[rival])=="rival"
            assert diagnostic_vote(arm,anchor,ref,y,None)=="unknown"
            with pytest.raises(ValueError):
                diagnostic_vote(arm,anchor,ref,ref,anchor)


def test_invalid_table_and_duplicate_time(group):
    p=group["0|00|0|person"][0]["prompt"].splitlines()
    p[2]=p[1][:5]+p[2][5:]
    with pytest.raises(ValueError):
        reg.decode("\n".join(p))
    p=group["0|00|0|person"][0]["prompt"].splitlines()
    p[9]=p[9].replace("K =","M =")
    with pytest.raises(ValueError):
        reg.decode("\n".join(p))
