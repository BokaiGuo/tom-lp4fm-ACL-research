"""Replay the frozen time-by-person contrasts, resampling whole configurations."""
import json
import re
from collections import Counter
from pathlib import Path
import numpy as np
import acl2027_time_owner_transfer as exp
from analyze_acl2027_perspective_cross import parse

ROOT=exp.ROOT
OUT=Path("results/acl2027/time_owner_transfer_v1")
digest=exp.d.digest


def replay_item(x):
    lines=x["prompt"].splitlines()
    records=sorted(re.fullmatch(r"10:(\d+) update (\w) sent to (\w+)\.",s).groups() for s in lines[1:7])
    name=lines[7].split("does ")[1].split()[0]
    own=[c for _,c,n in records if n==name]
    peer=[c for _,c,n in records if n not in ("nobody",name)]
    table=dict(re.findall(r"(\w) = (\w+)",lines[9]))
    ids=[own[1],own[0],peer[1],peer[0],records[-1][1],records[0][1]]
    if len(set(ids))!=6 or len(own)!=2 or len(peer)!=2:
        raise ValueError("invalid ownership")
    return dict(zip(("source","own_old","peer","peer_old","reality","unseen"),[table[c] for c in ids]))


def analyze(model):
    receipt=json.loads((ROOT/model/"receipt.json").read_text())
    protocol=json.loads((ROOT/"protocol.json").read_text())
    if (receipt["model"]!=model or receipt["protocol"]!=digest(ROOT/"protocol.json") or
        receipt["scores"]!=digest(ROOT/model/"scores.jsonl") or protocol["items"]!=digest(ROOT/"items.jsonl")
        or protocol["script"]!=digest(Path(exp.__file__)) or
        protocol["parser"]!=digest(Path(__file__).with_name("analyze_acl2027_perspective_cross.py"))):
        raise ValueError("hash mismatch")
    rows=list(map(json.loads,(ROOT/"items.jsonl").read_text().splitlines()))
    exp.validate(rows)
    results={}
    for x,r in zip(rows,map(json.loads,(ROOT/model/"scores.jsonl").read_text().splitlines()),strict=True):
        if x["row_id"]!=r["row_id"] or replay_item(x)!=x["colors"]:
            raise ValueError("item mismatch")
        cut=set(receipt["eos"]).isdisjoint(r["ids"])
        color=None if cut else parse("direct",r["text"])
        origin=next((k for k,c in x["colors"].items() if c==color),"unknown")
        if origin!=r["origin"] or cut!=r["cut"] or (cut and len(r["ids"])!=32):
            raise ValueError("score mismatch")
        b,dom,role,arm=x["row_id"].split("|")
        results[int(b),dom,int(role),arm]=origin
    report={"receipt":receipt,"analysis":digest(Path(__file__))}
    for dom in ("file","locker"):
        for group in ("all","forward","reverse"):
            bases=[b for b in range(24) if group=="all" or (b//6)%2==(group=="reverse")]
            draws=np.random.default_rng(418).integers(len(bases),size=(10000,len(bases)))
            arms={arm:np.array([[results[b,dom,i,arm] for i in range(2)] for b in bases]) for arm in exp.ARMS}
            counts={arm:dict(Counter(v.flatten()),joint=int((v=="source").all(axis=1).sum())) for arm,v in arms.items()}
            trans=Counter(a+"->"+b for a,b in zip(arms["p"].flatten(),arms["pt"].flatten()))
            stats={}
            for metric in ("source","joint","own_old","peer","unknown","reality","peer_old","unseen"):
                rates={k:((v=="source").all(axis=1).astype(float) if metric=="joint" else (v==metric).mean(axis=1))
                       for k,v in arms.items()}
                person=rates["pt"]-rates["p"]
                general=rates["t"]-rates["q"]
                stats[metric]={}
                for label,diff in (("pt-p",person),("t-q",general),("interaction",person-general)):
                    ci=np.percentile(diff[draws].mean(axis=1)*100,[2.5,97.5])
                    stats[metric][label]=[float(diff.mean()*100),*ci.tolist()]
            report[dom+"_"+group]=dict(counts=counts,transitions=trans,pp=stats)
            print(model,dom,group,[(k,counts[k].get("source",0),counts[k]["joint"],counts[k].get("own_old",0),
                  counts[k].get("peer",0),counts[k].get("unknown",0)) for k in ("p","pt")])
    return report


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    for m in ("llama","qwen25"):
        (OUT/(m+".json")).write_text(json.dumps(analyze(m),indent=2)+"\n")
    (OUT/"protocol.json").write_bytes((ROOT/"protocol.json").read_bytes())
