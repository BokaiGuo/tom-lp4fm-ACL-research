"""Fresh paired factorial test. Freeze all domains before inference."""
import argparse
import json
import random
from pathlib import Path
from itertools import product
from collections import Counter
import acl2027_perspective_cross as d

ROOT = Path("runs/acl2027_time_owner_transfer_v1")
PANEL = Path("runs/acl2027_cross_dev_20261224")
NAMES = "Ruth Carl Neil Rose Alan Nina Kate Eric Vera Ivan Sara Adam Nora Ryan Beth Dean Tess Fred Ella Joel Mona Hugo Lisa Leon".split()
ARMS = dict(q="relevant update for this question", p="relevant update for this person",
            t="latest update for this question", pt="latest update for this person")
PREDICTIONS = {
    "primary":"pt minus p in files: own_old decreases and peer increases for Qwen2.5 and Llama separately.",
    "secondary":"Qwen2.5 accuracy increases, Llama does not improve. Report both individual and joint.",
    "controls":"Repeat in lockers; compare t-q and interaction (pt-p)-(t-q); stratify by display.",
    "unit":"24 independent configurations paired across domains; 10000 base bootstrap percentile intervals, seed 418. Descriptive exploratory, no significance selection.",
    "scoring":"EOS required by token 32, strict single color; unknown counts as no success. Report coverage and paired transitions.",
}


def build():
    rng=random.Random(940173)
    rows=[]
    for b in range(24):
        names=rng.sample(NAMES,2)
        codes=rng.sample(d.IDS,6)
        colors=rng.sample(d.COLORS,6)
        table=dict(zip(codes,colors))
        times=sorted(rng.sample(range(10,60),6))
        assignment=["nobody"]+[names[int(i)] for i in ("0011","0101","0110","1001","1010","1100")[b%6]]+["nobody"]
        order=list(range(6))
        reverse=(b//6)%2
        if reverse:
            order.reverse()
        for domain in ("locker","file"):
            thing="the parcel's locker" if domain=="locker" else "the active file version"
            story=(f"Every private update identifies {thing} at its timestamp. Only the named recipient reads it. "
                   "Each person believes the update they received with the latest timestamp. "
                   "The update with the latest timestamp overall is accurate. Times are on the same day.\n")
            story+="".join(f"10:{times[i]} update {codes[i]} sent to {assignment[i]}.\n" for i in order)
            for role,name in enumerate(names):
                own=[codes[i] for i,v in enumerate(assignment) if v==name]
                peer=[codes[i] for i,v in enumerate(assignment) if v==names[1-role]]
                sources=dict(source=own[1],own_old=own[0],peer=peer[1],peer_old=peer[0],reality=codes[-1],unseen=codes[0])
                query=(f"Which locker does {name} believe the parcel is in?" if domain=="locker" else
                       f"Which file version does {name} believe is active?")
                key=("Locker" if domain=="locker" else "File version")+" key: "+"; ".join(f"{c} = {table[c]}" for c in d.IDS)
                for arm,cue in ARMS.items():
                    uid=f"{b}|{domain}|{role}|{arm}"
                    prompt=f"{story}{query}\nConsider the {cue}.\n{key}\nGive just the color.\nAnswer:"
                    rows.append(dict(row_id=uid,prompt=prompt,reverse=reverse,
                                     colors={s:table[c] for s,c in sources.items()}))
    return rows


def validate(rows):
    expected={f"{b}|{dom}|{role}|{arm}" for b,dom,role,arm in product(range(24),("locker","file"),range(2),ARMS)}
    if len(rows)!=384 or {r["row_id"] for r in rows}!=expected:
        raise ValueError("incomplete")
    for i in range(0,len(rows),4):
        group=rows[i:i+4]
        if len({r["prompt"].replace(ARMS[r["row_id"].split("|")[-1]],"CUE") for r in group})!=1:
            raise ValueError("noncue drift")
        for r in group:
            if set(r["colors"].values())!=set(d.COLORS) or r["colors"]!=group[0]["colors"]:
                raise ValueError("key drift")


def freeze():
    rows=build()
    validate(rows)
    ROOT.mkdir(exist_ok=False)
    d.atomic_jsonl(ROOT/"items.jsonl",rows)
    hashes={m:d.digest(PANEL/m/"manifest.json") for m in ("llama","qwen25")}
    (ROOT/"protocol.json").write_text(json.dumps(dict(predictions=PREDICTIONS,models=hashes,
        items=d.digest(ROOT/"items.jsonl"),script=d.digest(Path(__file__)),
        parser=d.digest(Path(__file__).with_name("analyze_acl2027_perspective_cross.py"))),indent=2))


def run(name):
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from analyze_acl2027_perspective_cross import parse
    meta=json.loads((ROOT/"protocol.json").read_text())
    src=PANEL/name/"manifest.json"
    if (d.digest(src)!=meta["models"][name] or d.digest(Path(__file__))!=meta["script"]
        or d.digest(ROOT/"items.jsonl")!=meta["items"]
        or d.digest(Path(__file__).with_name("analyze_acl2027_perspective_cross.py"))!=meta["parser"]):
        raise ValueError("frozen input drift")
    m=json.loads(src.read_text())
    path=Path(m["model"])
    for f,h in m["files"].items():
        if d.digest(path/f)!=h:
            raise ValueError("weight/tokenizer drift")
    rows=list(map(json.loads,(ROOT/"items.jsonl").read_text().splitlines()))
    validate(rows)
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token=tok.eos_token
    prefixes=[d.model_prefix(tok,r["prompt"]) for r in rows]
    for i in range(0,len(rows),4):
        lens=[len(tok.encode(t,add_special_tokens=False)) for t in prefixes[i:i+4]]
        if len(set(lens))!=1:
            raise ValueError(("unequal lengths",lens))
    dest=ROOT/name
    dest.mkdir(exist_ok=False)
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,device_map="cuda").eval()
    eos=model.generation_config.eos_token_id
    eos=set(eos if isinstance(eos,list) else [eos])
    scores=[]
    with torch.inference_mode():
        for i in range(0,len(rows),8):
            enc=tok(prefixes[i:i+8],padding=True,add_special_tokens=False,return_tensors="pt").to("cuda")
            seq=model.generate(**enc,do_sample=False,max_new_tokens=32,pad_token_id=tok.pad_token_id)
            for r,ids in zip(rows[i:i+8],seq[:,enc.input_ids.shape[1]:].tolist(),strict=True):
                text=tok.decode(ids,skip_special_tokens=True)
                cut=eos.isdisjoint(ids)
                color=None if cut else parse("direct",text)
                origin=next((s for s,v in r["colors"].items() if v==color),"unknown")
                scores.append(dict(row_id=r["row_id"],text=text,ids=ids,cut=cut,origin=origin))
            d.atomic_jsonl(dest/"scores.jsonl",scores)
    (dest/"receipt.json").write_text(json.dumps(dict(protocol=d.digest(ROOT/"protocol.json"),
        scores=d.digest(dest/"scores.jsonl"),eos=sorted(eos),model=name),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["freeze","llama","qwen25"])
    mode=p.parse_args().mode
    freeze() if mode=="freeze" else run(mode)
