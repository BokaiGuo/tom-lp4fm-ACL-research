"""Report bidirectional next-token changes without conditioning on correct baselines."""
import json
import sys
from collections import Counter,defaultdict
from statistics import mean
from pathlib import Path
from patch_acl2027_perspective_cross import pairs
from acl2027_perspective_cross import digest


def summarize(folder):
    path=folder/"paired.jsonl"
    rows=list(map(json.loads,path.read_text().splitlines()))
    groups=defaultdict(Counter)
    changes=defaultdict(list)
    for row,expected in zip(rows,pairs(),strict=True):
        if tuple(row[k] for k in ("site","kind","a","b"))!=expected:
            raise ValueError("unexpected pair")
        kind=row["kind"]
        group=groups[kind]
        menu=row["menu"]
        for i in (0,1):
            before,after=row["logits"][i],row["logits"][i+2]
            old,new=[menu.index(row["gold"][j]) for j in (i,1-i)]
            win=lambda v:v.index(max(v))
            group["directions"]+=1
            group["flip"]+=win(before)!=win(after)
            group["before_recipient"]+=win(before)==old
            group["after_recipient"]+=win(after)==old
            group["before_donor"]+=win(before)==new
            group["after_donor"]+=win(after)==new
            if old!=new:
                changes[kind].append((after[new]-after[old])-(before[new]-before[old]))
            if kind=="remap":
                # Map 1 is a left rotation of map 0; infer the donor color for the same ID.
                from acl2027_perspective_cross import prepare
                if "tables" not in locals():
                    tables={x["row_id"]:x["table"] for x in prepare()[1] if x["stage"]=="direct"}
                a,b=[tables[row[j]] for j in ("a","b")][::1 if i==0 else -1]
                code=next(c for c,v in a.items() if v==menu[win(before)])
                group["same_id_after_remap"]+=b[code]==menu[win(after)]
    for k,v in changes.items():
        groups[k]["mean_donor_shift"]=mean(v)
    return dict(groups=dict(groups),sha256=digest(path))


if __name__=="__main__":
    for name in sys.argv[1:]:
        folder=Path(name)
        report=summarize(folder)
        out=Path("results/acl2027/cross_dev_20261224")/(folder.name+".json")
        out.write_text(json.dumps(report,indent=2)+"\n")
        print(name,[(k,g["flip"],g["directions"],g.get("mean_donor_shift")) for k,g in report["groups"].items()])
