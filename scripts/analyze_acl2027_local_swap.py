"""Block-level diagnostics, including the unchanged peer and matched flips."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from acl2027_local_swap import ROOT, OUT, N, verified, digest, parse


def classify(pred,labels):
    if None in pred:
        return "unknown"
    for rule in ("first","last","gold","oldest"):
        target=[y[rule] if rule!="oldest" else (y["first"] if y["last"]==y["gold"] else y["last"]) for y in labels]
        if pred==target:
            return rule
    return "fixed" if len(set(pred))==1 else "mixed"


def interval(v):
    x=np.array(v,dtype=float)
    draws=np.random.default_rng(514).integers(N,size=(10000,N))
    return [x.mean(),*np.percentile(x[draws].mean(axis=1),[2.5,97.5])]


def replay(m):
    _,items=verified()
    folder=ROOT/m
    receipt=json.loads((folder/"receipt.json").read_text())
    if receipt["protocol"]!=digest(OUT/"protocol.json") or receipt["model"]!=m or receipt["scores"]!=digest(folder/"scores.jsonl"):
        raise ValueError("artifact drift")
    scores={}
    for (p,y),r in zip(items,map(json.loads,(folder/"scores.jsonl").read_text().splitlines()),strict=True):
        if r["row_id"]!=p["row_id"] or r["row_id"] in scores:
            raise ValueError("unmatched")
        cut=set(receipt["eos"]).isdisjoint(r["ids"])
        if not 1<=len(r["ids"])<=32 or (cut and len(r["ids"])!=32):
            raise ValueError("generation length")
        scores[r["row_id"]]=(None if cut else parse("direct",r["text"]),y)
    return receipt,scores


def summarize(scores,dom):
    counts=Counter()
    rules=Counter()
    blocks=[]
    changes={k:Counter() for k in ["time","id","both"]}
    for b in range(N):
        def cells(role):
            return [scores[f"{b}|{dom}|{tc}|{role}"] for tc in ("00","01","10","11")]
        target,peer=cells(0),cells(1)
        rule=classify(*map(list,zip(*target)))
        rules[rule]+=1
        block=Counter()
        for i,((x,y),(z,q)) in enumerate(zip(target,peer)):
            side="aligned" if i<2 else "conflict"
            block[side+"_n"]+=1
            block[side+"_first"]+=x==y["first"]
            block[side+"_last"]+=x==y["last"]
            block[side+"_target"]+=x==y["gold"]
            block[side+"_peer"]+=z==q["gold"]
            block[side+"_joint"]+=x==y["gold"] and z==q["gold"]
            block["unknown_target"]+=x is None
            block["unknown_peer"]+=z is None
        block["stable_peer"]=int(len(set(v for v,y in peer))==1 and peer[0][0] is not None)
        block["peer_all_correct"]=int(all(v==y["gold"] for v,y in peer))
        for label,edges in dict(time=[(0,2),(1,3)],id=[(0,1),(2,3)],both=[(0,3),(1,2)]).items():
            for i,j in edges:
                a,c=target[i][0],target[j][0]
                u,v=peer[i][0],peer[j][0]
                if None in (a,c,u,v):
                    changes[label]["unknown"]+=1
                    continue
                changes[label]["both" if a!=c and u!=v else "target" if a!=c else "peer" if u!=v else "neither"]+=1
                block[label+"_selectivity"]+=int(a!=c)-int(u!=v)
        counts.update(block)
        blocks.append(dict(base=b,rule=rule,**block))
    metrics={}
    for s in ("conflict","aligned"):
        metrics[s+"_last_minus_first"]=interval([(x[s+"_last"]-x[s+"_first"])/2 for x in blocks])
    for key in ("target","joint","peer"):
        metrics[key+"_aligned_minus_conflict"]=interval([(x["aligned_"+key]-x["conflict_"+key])/2 for x in blocks])
    for label in changes:
        metrics[label+"_change_target_minus_peer"]=interval([x.get(label+"_selectivity",0)/2 for x in blocks])
    return dict(counts=counts,rules=rules,changes=changes,metrics=metrics,blocks=blocks)


if __name__=="__main__":
    reports={}
    for m in ("llama","qwen25"):
        receipt,scores=replay(m)
        report=dict(receipt=receipt,analysis=digest(Path(__file__)))
        for dom in ("file","locker"):
            r=report[dom]=summarize(scores,dom)
            print(m,dom,r["counts"],r["rules"],r["changes"],r["metrics"]["conflict_last_minus_first"])
        reports[m]=report
        (OUT/(m+".json")).write_text(json.dumps(report,indent=2)+"\n")
    cross={}
    for dom in ("file","locker"):
        q,l=[reports[m][dom]["blocks"] for m in ("qwen25","llama")]
        for key in ("target","joint"):
            cross[dom+"_"+key]=interval([((a["aligned_"+key]-a["conflict_"+key])-
                                          (b["aligned_"+key]-b["conflict_"+key]))/2 for a,b in zip(q,l)])
    print(cross)
    (OUT/"interaction.json").write_text(json.dumps(cross,indent=2)+"\n")
