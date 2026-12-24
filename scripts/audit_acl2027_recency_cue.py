"""Replay cue transitions and check prompt pairing on each base."""
import json
import sys
from pathlib import Path
from collections import Counter, defaultdict
from acl2027_perspective_cross import digest, prepare
from analyze_acl2027_perspective_cross import read


def check(folder):
    rows=read(folder/"scores.jsonl")
    report=json.loads((folder/"summary.json").read_text())
    if digest(folder/"scores.jsonl")!=report["scores"]:
        raise ValueError("score hash")
    by_id=defaultdict(dict)
    for r in rows:
        k,arm=r["row_id"].rsplit("|",1)
        if arm in by_id[k]:
            raise ValueError("duplicate arm")
        by_id[k][arm]=r
    target={y["row_id"] for y in prepare()[1] if y["stage"]=="direct"}
    if set(by_id)!=target or len(rows)!=288:
        raise ValueError("incomplete")
    bases=defaultdict(Counter)
    for k,g in by_id.items():
        if set(g)!={"baseline","general","owner","recent"}:
            raise ValueError(k)
        for name,record in g.items():
            prompt=record["prefix"]
            if name!="baseline":
                before,key=prompt.split("Locker key:")
                if before.rstrip().rsplit("\n",1)[0]+"\nLocker key:"+key!=g["baseline"]["prefix"]:
                    raise ValueError("non-cue prompt mismatch")
        bases[k.split("|")[0]][g["baseline"]["origin"]+"->"+g["recent"]["origin"]]+=1
    if sum(bases.values(),Counter())!=report["transitions"]["baseline-recent"]:
        raise ValueError("transition mismatch")
    for arm in report["counts"]:
        if Counter(g[arm]["origin"] for g in by_id.values())!=report["counts"][arm]:
            raise ValueError("count mismatch")
    report["base_transitions"]=bases
    return report


if __name__=="__main__":
    for arg in sys.argv[1:]:
        path=Path(arg)
        result=check(path)
        out=Path("results/acl2027/cross_dev_20261224")/(path.name+".json")
        out.write_text(json.dumps(result,indent=2)+"\n")
        print(out,result["base_transitions"])
