"""Evaluate person/database interaction and exact alias tracking."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
import acl2027_registry_control as reg
from analyze_acl2027_local_swap import replay

WORLDS=("00","01","10","11")
HUMAN=("person","rename","recolor","reorder")


def interval(vals):
    x=np.asarray(vals,dtype=float)
    if x.shape!=(reg.old.N,):
        raise ValueError("incomplete blocks")
    idx=np.random.default_rng(718).integers(len(x),size=(10000,len(x)))
    return [x.mean(),*np.percentile(x[idx].mean(axis=1),[2.5,97.5])]


def predictions(anchor,reference,other):
    key=next(k for k,v in reference["by_id"].items() if v==anchor)
    return dict(color=anchor,identifier=other["by_id"][key],
                position=other["by_position"][reference["by_position"].index(anchor)],
                message=other["values"][reference["values"].index(anchor)])


def diagnostic_vote(arm,anchor,ref,other,answer):
    rival={"rename":"identifier","recolor":"color","reorder":"position"}[arm]
    choices=predictions(anchor,ref,other)
    if choices[rival]==choices["message"]:
        raise ValueError("undiagnostic control")
    if answer is None:
        return "unknown"
    return "message" if answer==choices["message"] else "rival" if answer==choices[rival] else "other"


def first_line(text):
    # Only an explicitly terminated line, never a partial final token.
    line,sep,_=text.strip(" \t").partition("\n")
    return reg.old.parse("direct",line) if sep else None


def audit(m, sensitivity=False):
    items=reg.verify(m)
    receipt=json.loads((reg.ROOT/m/"receipt.json").read_text())
    path=reg.ROOT/m/"scores.jsonl"
    if receipt["model"]!=m or receipt["scores"]!=reg.digest(path) or receipt["protocol"]!=reg.digest(reg.OUT/"protocol.json"):
        raise ValueError("receipt mismatch")
    _,prior=replay(m)
    scores={}
    for (p,y),r in zip(items,map(json.loads,path.read_text().splitlines()),strict=True):
        if r["row_id"]!=p["row_id"] or r["row_id"] in scores:
            raise ValueError("unpaired")
        cut=set(receipt["eos"]).isdisjoint(r["ids"])
        if not 1<=len(r["ids"])<=32 or (cut and len(r["ids"])!=32):
            raise ValueError("length")
        answer=None if cut else reg.old.parse("direct",r["text"])
        if sensitivity and answer is None:
            answer=first_line(r["text"])
        scores[p["row_id"]]=(answer,y)
    counts={a:Counter() for a in reg.ARMS}
    aliases={k:Counter() for k in ("all","fixed","nonfixed")}
    votes={k:{a:Counter() for a in HUMAN[1:]} for k in aliases}
    error_fates={g:{a:Counter() for a in HUMAN[1:]} for g in ("own_old","outside","correct")}
    blocks=[]
    for b in range(reg.old.N):
        def cell(tc,a="person",r=0):
            return scores[f"{b}|{tc}|{r}|{a}"]
        original=[prior[f"{b}|file|{tc}|0"][0] for tc in WORLDS]
        group="fixed" if None not in original and len(set(original))==1 else "nonfixed"
        block=dict(base=b,group=group)
        for a in reg.ARMS:
            c=counts[a]
            x=[cell(tc,a) for tc in WORLDS]
            for tc,(ans,y) in zip(WORLDS,x):
                c["n"]+=1
                c["correct"]+=ans==y["gold"]
                c["unknown"]+=ans is None
                if a in ("person","registry"):
                    z,q=cell(tc,a,1)
                    c["joint"]+=z==q["gold"] and ans==y["gold"]
                    c["peer_unknown"]+=z is None
                    c["peer_correct"]+=z==q["gold"]
                    if a=="person":
                        c["target_replay_diff"]+=ans!=prior[f"{b}|file|{tc}|0"][0]
                        c["peer_replay_diff"]+=z!=prior[f"{b}|file|{tc}|1"][0]
            for mode,pairs in dict(time=((0,2),(1,3)),display=((0,3),(1,2))).items():
                n=0
                for i,j in pairs:
                    (u,l),(v,r)=x[i],x[j]
                    if (l["gold"]!=r["gold"])!=(mode=="time"):
                        raise ValueError("incorrect pair")
                    n+=int(None not in (u,v) and u!=v)
                    c[mode+"_unknown"]+=None in (u,v)
                    c[mode+"_both_right"]+=u==l["gold"] and v==r["gold"]
                c[mode+"_flip"]+=n
                block[a+"_"+mode]=n/2
            block[a+"_gap"]=block[a+"_display"]-block[a+"_time"]
        hits=Counter()
        diffs=Counter()
        unresolved=False
        for tc,anchor in zip(WORLDS,original):
            ref=cell(tc)[1]
            origin=("correct" if anchor==ref["gold"] else
                    "own_old" if ref["values"].index(anchor) in ref["slots"] else "outside")
            for a in HUMAN:
                ans,y=cell(tc,a)
                unresolved|=ans is None
                if a!="person":
                    vote=diagnostic_vote(a,anchor,ref,y,ans)
                    fate=("unknown" if ans is None else "same_message" if vote=="message" else
                          "corrected" if ans==y["gold"] else "different_error")
                    error_fates[origin][a][fate]+=1
                    for sub in ("all",group):
                        votes[sub][a][vote]+=1
                    diffs[a]+=int(vote=="message")-int(vote=="rival")
                for k,pred in predictions(anchor,ref,y).items():
                    hits[k]+=ans==pred
        exact=[k for k,n in hits.items() if n==16]
        if len(exact)>1:
            raise ValueError("non-identifying aliases")
        label="unknown" if unresolved else exact[0] if exact else "mixed"
        block.update(exact=label,hits=hits,diagnostic_difference=diffs)
        for sub in ("all",group):
            aliases[sub]["blocks"]+=1
            aliases[sub]["exact_"+label]+=1
            for k,n in hits.items():
                aliases[sub]["hits_"+k]+=n
        blocks.append(block)
    ci={a:interval([x[a+"_gap"] for x in blocks]) for a in reg.ARMS}
    ci["interaction"]=interval([x["person_gap"]-x["registry_gap"] for x in blocks])
    for a in HUMAN[1:]:
        ci[a+"_message_minus_rival"]=interval([x["diagnostic_difference"][a]/4 for x in blocks])
    gap=ci["interaction"][0]
    bounds=[gap-(counts["person"]["time_unknown"]+counts["registry"]["display_unknown"])/72,
            gap+(counts["person"]["display_unknown"]+counts["registry"]["time_unknown"])/72]
    return dict(receipt=receipt,script=reg.digest(Path(__file__)),counts=counts,sensitivity=sensitivity,
                aliases=aliases,intervals=ci,blocks=blocks,diagnostic_votes=votes,interaction_bounds=bounds,
                error_fates=error_fates)


if __name__=="__main__":
    for model in ("llama","qwen25"):
        report=audit(model)
        report["first_line_sensitivity"]=audit(model,True)
        (reg.OUT/(model+".json")).write_text(json.dumps(report,indent=2)+"\n")
        print(model,report["counts"],report["aliases"],report["intervals"])
