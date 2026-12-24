"""Matched nonhuman retrieval and three independently permuted interfaces."""
import json
import random
import re
import sys
from pathlib import Path

import acl2027_local_swap as old
from acl2027_local_swap import d, digest

ROOT=Path("runs/acl2027_registry_control_v1")
OUT=Path("results/acl2027/registry_control_v1")
ARMS=("person","registry","rename","recolor","reorder")
RULES={
    "contrast":"For target query compare display-only minus time-only flip rates (two edges per block each). Primary: Qwen person minus registry; positive would support larger susceptibility in person framing. Report Llama separately.",
    "controls":"Preserve six records, query name and key; change framing to named databases. Compare target accuracy, joint accuracy, correct both time endpoints, and coverage. Unknown never a success or a flip.",
    "aliases":"On original fixed-color blocks report exact predictions across all four cells and all four human renderings. Track the original output as a color, a key ID, key position or message slot within each cell. Mixed and unknown separate. Also report agreement on unselected blocks.",
    "design":"Reused 36 file configurations. Rerun unchanged baseline, no training. Exploratory paired block percentile bootstrap 10000 seed 718. Same strict EOS single-color rule, 32 tokens."
}


def derange(rng):
    while True:
        perm=rng.sample(range(6),6)
        if all(i!=v for i,v in enumerate(perm)):
            return perm


def decode(prompt):
    lines=prompt.splitlines()
    events=[re.fullmatch(r"11:(\d\d) update (\w) sent to (\w+)\.",s).groups() for s in lines[1:7]]
    name=lines[7].split("does ")[1].split()[0]
    pairs=re.findall(r"(\w) = (\w+)",lines[9])
    table=dict(pairs)
    slots=[i for i,(_,_,n) in enumerate(events) if n==name]
    if (len(slots)!=2 or len(set(t for t,_,_ in events))!=6 or
        sorted(c for _,c,_ in events)!=sorted(d.IDS) or set(table)!=set(d.IDS)
        or len(pairs)!=6 or set(table.values())!=set(d.COLORS)):
        raise ValueError("invalid key or timeline")
    values=[table[c] for _,c,_ in events]
    return dict(gold=values[max(slots,key=lambda i:events[i][0])],values=values,
                by_id=table,by_position=list(table.values()),slots=slots)


def design():
    _,items=old.verified()
    for p,y in items:
        b,domain,tc,role=p["row_id"].split("|")
        if domain!="file":
            continue
        rng=random.Random(715001+int(b))
        ids,cols,order=[derange(rng) for _ in range(3)]
        orig=p["prompt"].splitlines()
        pairs=re.findall(r"(\w) = (\w+)",orig[9])
        name=orig[7].split("does ")[1].split()[0]
        ref=decode(p["prompt"])
        if ref["gold"]!=y["gold"]:
            raise ValueError("parent label")
        for arm in ARMS if role=="0" else ARMS[:2]:
            lines=orig.copy()
            key=pairs.copy()
            if arm=="registry":
                lines[0]=("Every private update identifies the active file version at its timestamp. "
                          "Only the named database stores it. Each database uses the update it received with the latest timestamp. "
                          "The update with the latest timestamp overall is accurate. Times are on the same day.")
                lines[7]=f"Which file version does {name} list as active?"
                lines[8]="Consider the relevant update for this database."
            if arm=="rename":
                trans={k:pairs[ids[i]][0] for i,(k,v) in enumerate(pairs)}
                for i in range(1,7):
                    lines[i]=re.sub(r"(?<=update )\w",lambda m:trans[m[0]],orig[i])
                key=[(trans[k],v) for k,v in pairs]
            if arm=="recolor":
                key=[(k,pairs[cols[i]][1]) for i,(k,v) in enumerate(pairs)]
            if arm=="reorder":
                key=[pairs[i] for i in order]
            lines[9]="File version key: "+"; ".join(f"{k} = {v}" for k,v in key)
            prompt="\n".join(lines)
            lab=decode(prompt)
            if arm=="recolor":
                if any(a==z for a,z in zip(ref["values"],lab["values"])):
                    raise ValueError("unchanged color")
            elif ref["values"]!=lab["values"]:
                raise ValueError("message drift")
            if arm=="registry" and (ref!=lab or orig[1:7]!=lines[1:7]):
                raise ValueError("registry drift")
            uid=f"{b}|{tc}|{role}|{arm}"
            yield dict(row_id=uid,prompt=prompt),dict(row_id=uid,**lab)


def files():
    items=list(design())
    expected={f"{b}|{tc}|{role}|{arm}" for b in range(old.N) for tc in ("00","01","10","11")
              for role in (0,1) for arm in (ARMS if role==0 else ARMS[:2])}
    if len(items)!=len(expected) or len({p["prompt"] for p,_ in items})!=len(expected) or {p["row_id"] for p,_ in items}!=expected:
        raise ValueError("coverage")
    return items


def freeze():
    items=files()
    ROOT.mkdir(exist_ok=False)
    OUT.mkdir(parents=True,exist_ok=False)
    hashes={}
    for filename,rows in zip(("prompts","labels"),zip(*items)):
        path=ROOT/(filename+".jsonl")
        d.atomic_jsonl(path,list(rows))
        hashes[path.name]=digest(path)
    baseline={m:digest(old.ROOT/m/"scores.jsonl") for m in ("llama","qwen25")}
    meta=dict(rules=RULES,script=digest(Path(__file__)),inputs=hashes,baseline=baseline,
              parent=digest(old.OUT/"protocol.json"))
    (OUT/"protocol.json").write_text(json.dumps(meta,indent=2))


def verify(m):
    meta=json.loads((OUT/"protocol.json").read_text())
    if (digest(Path(__file__))!=meta["script"] or digest(old.OUT/"protocol.json")!=meta["parent"]
        or digest(old.ROOT/m/"scores.jsonl")!=meta["baseline"][m]):
        raise ValueError("drift")
    items=files()
    for f,rows in zip(("prompts.jsonl","labels.jsonl"),zip(*items)):
        if digest(ROOT/f)!=meta["inputs"][f] or list(map(json.loads,(ROOT/f).read_text().splitlines()))!=list(rows):
            raise ValueError("design drift")
    return items


def run(m):
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    items=verify(m)
    src=old.parent.PANEL/m/"manifest.json"
    if digest(src)!=json.loads((old.OUT/"protocol.json").read_text())["models"][m]:
        raise ValueError("model")
    manifest=json.loads(src.read_text())
    path=Path(manifest["model"])
    if any(digest(path/f)!=h for f,h in manifest["files"].items()):
        raise ValueError("checkpoint drift")
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token=tok.eos_token
    prefixes=[d.model_prefix(tok,p["prompt"]) for p,y in items]
    widths={}
    for (p,_),t in zip(items,prefixes):
        b,tc,r,a=p["row_id"].split("|")
        widths.setdefault((b,r,a=="registry"),set()).add(len(tok.encode(t,add_special_tokens=False)))
    if any(len(v)!=1 for v in widths.values()):
        raise ValueError("within-arm token mismatch")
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
    deltas=[next(iter(widths[b,r,True]))-next(iter(widths[b,r,False])) for b,r,a in widths if not a]
    (dest/"receipt.json").write_text(json.dumps(dict(model=m,protocol=digest(OUT/"protocol.json"),
        scores=digest(dest/"scores.jsonl"),eos=sorted(eos),torch=str(torch.__version__),
        registry_minus_person_tokens=[min(deltas),max(deltas)]),indent=2))


if __name__=="__main__":
    mode=sys.argv[1]
    freeze() if mode=="freeze" else run(mode)
