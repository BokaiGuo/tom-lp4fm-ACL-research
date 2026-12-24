"""Score precomputed decisions without accessing model weights."""
import json
import math
from pathlib import Path
import numpy as np
import acl2027_platform_forecast as f


def interval(x):
    v=np.asarray(x,dtype=float).reshape(f.N,-1)
    draws=np.random.default_rng(861).integers(f.N,size=(10000,f.N))
    s=np.nansum(v,axis=1)
    n=np.isfinite(v).sum(axis=1)
    if not n.sum():
        return None
    count=n[draws].sum(axis=1)
    valid=count>0
    return [s.sum()/n.sum(),*np.percentile(s[draws].sum(axis=1)[valid]/count[valid],[2.5,97.5])]


def loss(p,ans,gold,conditional):
    if ans is None or (conditional and ans==gold):
        return np.nan
    return -math.log(p[ans]/(1-p[gold] if conditional else 1))


def read_scores(m,items,sensitivity):
    folder=f.ROOT/m
    rec=json.loads((folder/"receipt.json").read_text())
    if rec["model"]!=m or rec["scores"]!=f.digest(folder/"scores.jsonl") or rec["protocol"]!=f.digest(f.OUT/"protocol.json"):
        raise ValueError("receipt mismatch")
    result=[]
    for r,(p,y) in zip(map(json.loads,(folder/"scores.jsonl").read_text().splitlines()),items,strict=True):
        if r["row_id"]!=p["row_id"]:
            raise ValueError("order mismatch")
        cut=set(rec["eos"]).isdisjoint(r["ids"])
        if not 1<=len(r["ids"])<=32 or (cut and len(r["ids"])!=32):
            raise ValueError("length")
        ans=None if cut else f.old.parse("direct",r["text"])
        if sensitivity and ans is None and "\n" in r["text"]:
            ans=f.old.parse("direct",r["text"].split("\n")[0])
        result.append(ans)
    return result


def score(items,forecast,sensitivity):
    results={}
    states={}
    for m in f.MODELS:
        answers=read_scores(m,items,sensitivity)
        states[m]=np.array([-1 if a is None else int(a==y["gold"]) for a,(p,y) in zip(answers,items)])
        report=results[m]=dict(unknown=answers.count(None),wrong=int(sum(states[m]==0)))
        for cond in (False,True):
            values={method:np.array([loss(forecast["pred"][y["row_id"]][m][method],a,y["gold"],cond)
                          for a,(p,y) in zip(answers,items)]) for method in f.METHODS}
            report["wrong_only" if cond else "all_mapped"]={
                method:dict(nll=float(np.nanmean(v)) if np.isfinite(v).any() else None,
                            time_minus_method=interval(values["time"]-v)) for method,v in values.items()}
    for target in ("single","joint"):
        s=states
        if target=="joint":
            s={m:np.array([0 if 0 in pair else min(pair) for pair in v.reshape(-1,2)]) for m,v in states.items()}
        success={m:(v==1).astype(int) for m,v in s.items()}
        result=results[target]={"fixed":{m:int(v.sum()) for m,v in success.items()}}
        chosen={}
        hits={}
        for method,policy in forecast["policy"][target].items():
            chosen[method]=np.array([success[m][i] for i,m in enumerate(policy["choose"])])
            hits[method]={}
            row=result[method]=dict(correct=int(chosen[method].sum()),llama=policy["choose"].count("llama"))
            for m,ids in policy["screen"].items():
                sel=np.zeros(len(s[m]),dtype=bool)
                sel[ids]=True
                if sel.sum()!=len(sel)//5:
                    raise ValueError("review budget")
                hits[method][m]=(sel & (s[m]==0)).astype(int)
                row[m]=dict(errors=int(hits[method][m].sum()),unknown=int((s[m][ids]<0).sum()))
        for k in chosen:
            result[k]["time_minus_method_success"]=interval(chosen["time"]-chosen[k])
            for m in f.MODELS:
                result[k][m]["time_minus_method_hits_per_budget"]=interval((hits["time"][m]-hits[k][m])*5)
    return results


if __name__=="__main__":
    meta,items=f.verified()
    forecast=json.loads((f.OUT/"forecast.json").read_text())
    if f.predict(items,{m:f.calibration(m) for m in f.MODELS})!=forecast:
        raise ValueError("forecast replay mismatch")
    report=dict(protocol=f.digest(f.OUT/"protocol.json"),script=f.digest(Path(__file__)),
                primary=score(items,forecast,False),first_line=score(items,forecast,True))
    (f.OUT/"analysis.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    for mode in ("primary","first_line"):
        r=report[mode]
        for m in f.MODELS:
            print(mode,m,r[m]["unknown"],r[m]["wrong"],r[m]["wrong_only"]["owner"],r[m]["wrong_only"]["time"])
        for t in ("single","joint"):
            print(t,r[t]["fixed"],[(k,r[t][k]["correct"],*[r[t][k][m]["errors"] for m in f.MODELS]) for k in f.METHODS])
