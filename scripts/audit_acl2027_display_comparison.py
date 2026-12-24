"""Compare models on identical paired displays; keep both decision targets."""
import json
from pathlib import Path
import numpy as np
from acl2027_paired_display import ROOT, OUT, design, digest, parse


def replay(model):
    folder=ROOT/("display_"+model)
    meta=json.loads((OUT/(folder.name+".json")).read_text())
    plan=json.loads((folder/"plan.json").read_text())
    if (plan["model"]!=model or plan["pairs"]!=digest(folder/"pairs.jsonl") or
        meta["scores"]!=digest(folder/"scores.jsonl") or meta["plan"]!=digest(folder/"plan.json")):
        raise ValueError("artifact drift")
    eos=set(json.loads((ROOT/model/"receipt.json").read_text())["eos"])
    scores={}
    for x,y,r in zip(design(),map(json.loads,(folder/"pairs.jsonl").read_text().splitlines()),
                     map(json.loads,(folder/"scores.jsonl").read_text().splitlines()),strict=True):
        if x!=y or x["row_id"]!=r["row_id"] or r["row_id"] in scores:
            raise ValueError("invalid pair")
        c=None if eos.isdisjoint(r["ids"]) else parse("direct",r["text"])
        if (c is None and r["origin"]!="unknown") or x["colors"].get(r["origin"])!=c:
            raise ValueError("inconsistent output")
        scores[r["row_id"]]=None if c is None else int(c==x["colors"]["source"])
    return scores


def compare(fill=0):
    q,l=replay("qwen25"),replay("llama")
    draws=np.random.default_rng(418).integers(24,size=(10000,24))
    result={}
    for dom in ("locker","file"):
        a=np.array([[[[fill if (v:=s[f"{b}|{dom}|{r}|p|{o}"]) is None else v for r in range(2)] for o in range(2)]
                    for b in range(24)] for s in (q,l)])
        for metric,v in (("single",a.mean(axis=-1)),("joint",a.prod(axis=-1))):
            gap=v[0]-v[1]
            result[dom+"_"+metric]={}
            for k,x in (("forward",gap[:,0]),("reverse",gap[:,1]),("interaction",gap[:,0]-gap[:,1])):
                result[dom+"_"+metric][k]=[x.mean()*100,*np.percentile(x[draws].mean(axis=1)*100,[2.5,97.5])]
    return result


if __name__=="__main__":
    result=dict(primary=compare(),unknown_correct=compare(1))
    (OUT/"comparison.json").write_text(json.dumps(result,indent=2))
    print(result)
