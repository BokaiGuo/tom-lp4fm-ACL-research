"""Separate changing answers from correctly following a change in truth."""
from collections import Counter
from pathlib import Path
import json
from analyze_acl2027_local_swap import replay,interval,OUT,N,digest


def edge(a,b,should_change):
    (x,l),(y,r)=a,b
    if (l["gold"]!=r["gold"])!=should_change:
        raise ValueError("invalid counterfactual")
    if x is None or y is None:
        return "unknown"
    if x==l["gold"] and y==r["gold"]:
        return "both_correct"
    if should_change and x==r["gold"] and y==l["gold"]:
        return "both_old"
    return "changed_other" if x!=y else "same_other"


def audit(scores,dom):
    result={}
    for role in (0,1):
        rates=[]
        totals=Counter()
        for b in range(N):
            cells=[scores[f"{b}|{dom}|{tc}|{role}"] for tc in ("00","01","10","11")]
            contrast=0
            for name,pairs in dict(time=((0,2),(1,3)),id=((0,1),(2,3)),display=((0,3),(1,2))).items():
                required=role==0 and name!="display"
                for i,j in pairs:
                    category=edge(cells[i],cells[j],required)
                    totals[name+"_"+category]+=1
                    if category=="unknown":
                        continue
                    if cells[i][0]!=cells[j][0]:
                        totals[name+"_changed"]+=1
                        contrast+=dict(time=-1,id=0,display=1)[name]
            rates.append(contrast/2)
        result[str(role)]=dict(counts=totals,display_minus_time_change=interval(rates))
    return result


if __name__=="__main__":
    report={"script":digest(Path(__file__))}
    for m in ("llama","qwen25"):
        receipt,scores=replay(m)
        report[m]=dict(receipt=receipt)
        for dom in ("file","locker"):
            report[m][dom]=audit(scores,dom)
            print(m,dom,report[m][dom]["0"])
    (OUT/"pair_audit.json").write_text(json.dumps(report,indent=2)+"\n")
