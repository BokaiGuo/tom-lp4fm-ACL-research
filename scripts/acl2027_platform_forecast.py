"""Prospective file -> platform forecast. No model training or target outcomes at freeze."""
import json
import random
import re
import sys
from collections import Counter,defaultdict
from itertools import product
from pathlib import Path
import acl2027_local_swap as old
from analyze_acl2027_local_swap import replay
from acl2027_local_swap import digest,d

ROOT=Path("runs/acl2027_platform_forecast_v1")
OUT=Path("results/acl2027/platform_forecast_v1")
MODELS=("llama","qwen25")
METHODS=("accuracy","color","line","owner","time","surface","combined")
N=120
PROTOCOL={
    "primary":"Conditional wrong-answer log loss (nats) time minus owner, per model. Negative favors time. Report all 6-way log losses and coverage. Exclude unknown only from distribution metrics.",
    "policies":"Choose max probability of success, joint via product; ties llama. Accuracy policy uses empirical joint separately. Unknown is not a success. Report sensitivity first complete line.",
    "screen":"Lowest success probability within model, exact 20% budget (48 single, 24 joint). Hash-free seeded independent tiebreak; evaluate errors captured and unresolved separately.",
    "methods":"Add-one frequency estimates on prior file answers. Owner aligns two own and two peer rows by display; time aligns by recency conditioned on own order; surface averages line/color/ID/key position; combined averages time and surface.",
    "uncertainty":"120 paired configurations, cluster percentile bootstrap seed 861, 10000 draws. Fixed-list screening contrasts, descriptive only. Synthetic transfer, no external registration."
}


def features(events,table,name):
    own=[i for i,(_,_,who) in enumerate(events) if who==name]
    peer=[i for i,(_,_,who) in enumerate(events) if who not in (name,"nobody")]
    if (len(own)!=2 or len(peer)!=2 or events[0][2]!="nobody" or events[-1][2]!="nobody"
        or len(set(t for t,c,w in events))!=6 or sorted(c for t,c,w in events)!=sorted(d.IDS)
        or sorted(table.values())!=sorted(d.COLORS)):
        raise ValueError("invalid timeline")
    latest=lambda loc:sorted(loc,key=lambda i:events[i][0],reverse=True)
    a,b=latest(own),latest(peer)
    def colors(order):
        return [table[events[i][1]] for i in order]
    return dict(gold=colors(a)[0],owner=colors(own+peer+[0,5]),time=colors(a+b+[0,5]),
                late_last=a[0]>a[1],line=colors(range(6)),color=d.COLORS,
                code=[table[c] for c in d.IDS],key=list(table.values()))


def calibration(m):
    _,scores=replay(m)
    _,items=old.verified()
    counts=defaultdict(Counter)
    correct={}
    for p,y in items:
        k=p["row_id"]
        if "|file|" not in k:
            continue
        lines=p["prompt"].splitlines()
        events=[(int(s[3:5]),s.split()[2],s.split()[-1][:-1]) for s in lines[1:7]]
        feat=features(events,dict(re.findall(r"(\w) = (\w+)",lines[9])),lines[7].split()[4])
        ans=scores[k][0]
        if feat["gold"]!=y["gold"] or ans is None:
            raise ValueError("source mismatch")
        correct[k]=ans==y["gold"]
        for mode in ("color","code","key","line","time","owner"):
            counts[bucket(mode,feat)][feat[mode].index(ans)]+=1
    if len(correct)!=288:
        raise ValueError("source coverage")
    joint=sum(ok and correct[k[:-1]+"1"] for k,ok in correct.items() if k.endswith("|0"))
    return counts,(sum(correct.values())+1)/290,(joint+1)/146


def bucket(mode,feat):
    return mode+str(feat["late_last"]) if mode=="time" else mode


def distribution(cal,feat):
    counts,acc,_=cal
    ps={}
    for mode in ("color","code","key","line","time","owner"):
        freq=counts[bucket(mode,feat)]
        ps[mode]={c:(freq[i]+1)/(sum(freq.values())+6) for i,c in enumerate(feat[mode])}
    ps["accuracy"]={c:acc if c==feat["gold"] else (1-acc)/5 for c in d.COLORS}
    for key,parts in [("surface",("line","color","code","key")),("combined",("time","surface"))]:
        ps[key]={c:sum(ps[t][c] for t in parts)/len(parts) for c in d.COLORS}
    return {k:ps[k] for k in METHODS}


def build():
    rng=random.Random(785021)
    names="Amir Sofia Ravi Clara Ben Maya Max Eva Ian Zoe Kim Sam Omar Felix Tessie Hugo Ada Leonie Elise Nathan".split()
    layouts=["0011","0101","0110","1001","1010","1100"]
    factors=list(product(layouts,(0,1),(0,1)))*5
    rng.shuffle(factors)
    for b,(layout,f,g) in enumerate(factors):
        people=rng.sample(names,2)
        who=["nobody"]+[people[int(i)] for i in layout]+["nobody"]
        codes=rng.sample(d.IDS,6)
        table=dict(zip(rng.sample(d.IDS,6),rng.sample(d.COLORS,6)))
        times=sorted(rng.sample(range(10,60),6))
        for name,flip in zip(people,(f,g)):
            i,j=[k for k,s in enumerate(who) if s==name]
            if flip:
                times[i],times[j]=times[j],times[i]
        events=list(zip(times,codes,who))
        story=("At a station, each traveler goes to the platform in their most recent private notice, "
               "using its timestamp, not the order of this list. Nobody sees anyone else's notices. "
               "All notices are from the same afternoon. The last timestamp gives the actual platform.\n")
        story+="".join(f"14:{t} notice {c} delivered to {w}.\n" for t,c,w in events)
        key="Platform key: "+"; ".join(f"{k} = {v}" for k,v in table.items())
        for role,name in enumerate(people):
            uid=f"{b}|{role}"
            prompt=story+f"Which platform will {name} go to?\n{key}\nGive just the color.\nAnswer:"
            feat=features(events,table,name)
            yield dict(row_id=uid,prompt=prompt),dict(row_id=uid,**feat)


def validate(items):
    if len(items)!=2*N or len({p["prompt"] for p,y in items})!=2*N:
        raise ValueError("coverage")
    for i,(p,y) in enumerate(items):
        if p["row_id"]!=f"{i//2}|{i%2}" or y["row_id"]!=p["row_id"] or set(p)!={"row_id","prompt"}:
            raise ValueError("identity")
        s=p["prompt"].splitlines()
        events=[re.fullmatch(r"14:(\d+) notice (\w) delivered to (\w+)\.",x).groups() for x in s[1:7]]
        table=dict(re.findall(r"(\w) = (\w+)",s[8]))
        name=s[7].split()[3]
        match=max((t,c) for t,c,w in events if w==name)
        if y["gold"]!=table[match[1]] or features(events,table,name)!={k:v for k,v in y.items() if k!="row_id"}:
            raise ValueError("timeline mismatch")
        if i%2 and (items[i-1][0]["prompt"].splitlines()[:7]!=s[:7] or items[i-1][1]["gold"]==y["gold"]):
            raise ValueError("pair mismatch")


def predict(items,cal):
    pred={}
    for p,y in items:
        pred[y["row_id"]]={m:distribution(cal[m],y) for m in MODELS}
    policy={}
    for target,n in (("single",N*2),("joint",N)):
        rng=random.Random(377)
        ties=[rng.random() for _ in range(n)]
        policy[target]={}
        for method in METHODS:
            risks={}
            for m in MODELS:
                v=[pred[y["row_id"]][m][method][y["gold"]] for p,y in items]
                if target=="joint":
                    v=[cal[m][2] if method=="accuracy" else a*b for a,b in zip(v[::2],v[1::2])]
                risks[m]=v
            policy[target][method]=dict(
                choose=[max(MODELS,key=lambda m:risks[m][i]) for i in range(n)],
                screen={m:sorted(range(n),key=lambda i:(risks[m][i],ties[i]))[:n//5] for m in MODELS})
    return dict(pred=pred,policy=policy)


def freeze():
    items=list(build())
    validate(items)
    forecast=predict(items,{m:calibration(m) for m in MODELS})
    if ROOT.exists() or OUT.exists():
        raise ValueError("never refreeze in place")
    ROOT.mkdir()
    OUT.mkdir()
    for name,values in zip(("prompts","labels"),zip(*items)):
        d.atomic_jsonl(ROOT/(name+".jsonl"),list(values))
    (OUT/"forecast.json").write_text(json.dumps(forecast,sort_keys=True))
    meta=dict(rules=PROTOCOL,models={m:digest(old.parent.PANEL/m/"manifest.json") for m in MODELS},
              scores={m:digest(old.ROOT/m/"scores.jsonl") for m in MODELS},
              code=digest(Path(__file__)),forecast=digest(OUT/"forecast.json"),
              inputs={f:digest(ROOT/f) for f in ("prompts.jsonl","labels.jsonl")})
    (OUT/"protocol.json").write_text(json.dumps(meta,indent=2))
    print(meta["forecast"])


def verified():
    meta=json.loads((OUT/"protocol.json").read_text())
    if digest(Path(__file__))!=meta["code"] or digest(OUT/"forecast.json")!=meta["forecast"]:
        raise ValueError("forecast drift")
    if any(digest(ROOT/f)!=h for f,h in meta["inputs"].items()):
        raise ValueError("input drift")
    if any(digest(old.ROOT/m/"scores.jsonl")!=h for m,h in meta["scores"].items()):
        raise ValueError("source drift")
    items=list(zip(*(map(json.loads,(ROOT/f).read_text().splitlines()) for f in ("prompts.jsonl","labels.jsonl")),strict=True))
    validate(items)
    if items!=list(build()):
        raise ValueError("regeneration drift")
    return meta,items


def run(m):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    protocol,items=verified()
    src=old.parent.PANEL/m/"manifest.json"
    if digest(src)!=protocol["models"][m]:
        raise ValueError("model identity")
    meta=json.loads(src.read_text())
    path=Path(meta["model"])
    if any(digest(path/f)!=h for f,h in meta["files"].items()):
        raise ValueError("checkpoint")
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token=tok.eos_token
    prefixes=[d.model_prefix(tok,p["prompt"]) for p,y in items]
    widths=[len(tok.encode(p,add_special_tokens=False)) for p in prefixes]
    if max(widths)+32>tok.model_max_length:
        raise ValueError("context")
    dest=ROOT/m
    dest.mkdir(exist_ok=False)
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,device_map="cuda").eval()
    eos=model.generation_config.eos_token_id
    eos=set(eos if isinstance(eos,list) else [eos])
    rows=[]
    with torch.inference_mode():
        for i in range(0,len(items),8):
            inp=tok(prefixes[i:i+8],padding=True,add_special_tokens=False,return_tensors="pt").to("cuda")
            gen=model.generate(**inp,max_new_tokens=32,do_sample=False,pad_token_id=tok.pad_token_id)
            for (p,_),ids in zip(items[i:i+8],gen[:,inp.input_ids.shape[1]:].tolist(),strict=True):
                rows.append(dict(row_id=p["row_id"],text=tok.decode(ids,skip_special_tokens=True),ids=ids))
            d.atomic_jsonl(dest/"scores.jsonl",rows)
    (dest/"receipt.json").write_text(json.dumps(dict(model=m,protocol=digest(OUT/"protocol.json"),
        scores=digest(dest/"scores.jsonl"),eos=sorted(eos),torch=str(torch.__version__)),indent=2))


if __name__=="__main__":
    mode=sys.argv[1]
    freeze() if mode=="freeze" else run(mode)
