"""Cross target timestamp order and ID order while holding the peer fixed."""
import json
import random
import sys
from pathlib import Path
from itertools import product

import acl2027_time_owner_transfer as parent
from analyze_acl2027_time_owner_transfer import replay_item, digest, parse

d=parent.d
ROOT=Path("runs/acl2027_local_swap_v1")
OUT=Path("results/acl2027/local_swap_v1")
N=36
RULES={
    "primary":"File, all 36 blocks. In both latest-first conflict cells compare last minus first personal record selections. Qwen positive, Llama negative. Also report all cells.",
    "strict":"Across 4 cells classify exact first, last, latest, oldest, fixed, mixed, unknown. Compare full first vs last; report peer stability separately.",
    "controls":"Locker paired transfer, peer query and peer time order balanced. Compare time-only, ID-only, both changes. For both changes, report change in answers vs peer change.",
    "scoring":"Strict single-color completed answer at 32 tokens. Unmapped = not successful, never a first/last choice. Report individual and joint accuracy.",
    "uncertainty":"Paired 36-block percentile bootstrap seed 514, 10000 draws. Local prospective exploratory test, no external registration."
}


def design():
    rng=random.Random(483711)
    pool="June Blake Dana Finn Tess Dale Glen Iris Hope Noel Gwen Seth Mia Lee Cora Will Jade Walt Lena Cole".split()
    for b in range(N):
        names=rng.sample(pool,2)
        ids=rng.sample(d.IDS,6)
        table=dict(zip(ids,rng.sample(d.COLORS,6)))
        times=sorted(rng.sample(range(10,60),6))
        layout=("0011","0101","0110","1001","1010","1100")[b%6]
        slots=[i+1 for i,k in enumerate(layout) if k=="0"]
        peer=[i+1 for i,k in enumerate(layout) if k=="1"]
        people=["nobody"]+[names[int(i)] for i in layout]+["nobody"]
        def flip(lst,where):
            u,v=where
            lst[u],lst[v]=lst[v],lst[u]
        if (b//6)%2:
            flip(times,peer)
        for dom,t,c,role in product(("file","locker"),range(2),range(2),range(2)):
            ts,codes=times.copy(),ids.copy()
            if t:
                flip(ts,slots)
            if c:
                flip(codes,slots)
            thing="the active file version" if dom=="file" else "the parcel's locker"
            story=(f"Every private update identifies {thing} at its timestamp. Only the named recipient reads it. "
                   "Each person believes the update they received with the latest timestamp. "
                   "The update with the latest timestamp overall is accurate. Times are on the same day.\n")
            story+="".join(f"11:{ts[i]} update {codes[i]} sent to {people[i]}.\n" for i in range(6))
            name=names[role]
            query=(f"Which file version does {name} believe is active?" if dom=="file" else
                   f"Which locker does {name} believe the parcel is in?")
            key=("File version" if dom=="file" else "Locker")+" key: "+"; ".join(f"{k} = {table[k]}" for k in d.IDS)
            uid=f"{b}|{dom}|{t}{c}|{role}"
            prompt=f"{story}{query}\nConsider the relevant update for this person.\n{key}\nGive just the color.\nAnswer:"
            loc=peer if role else slots
            pair=[table[codes[i]] for i in loc]
            gold=table[codes[max(loc,key=lambda i:ts[i])]]
            yield dict(row_id=uid,prompt=prompt),dict(row_id=uid,gold=gold,first=pair[0],last=pair[1])


def check(items):
    if len(items)!=N*16 or len(set(p["prompt"] for p,y in items))!=N*16:
        raise ValueError("coverage")
    lookup={p["row_id"]:(p,y) for p,y in items}
    for b,dom,tc,r in product(range(N),("file","locker"),("00","01","10","11"),range(2)):
        k=f"{b}|{dom}|{tc}|{r}"
        p,y=lookup[k]
        if y["row_id"]!=k or set(p)!={"row_id","prompt"}:
            raise ValueError("metadata")
        # Replay using the previous independent timestamp parser (same-day hour).
        replay=replay_item(dict(prompt=p["prompt"].replace("11:","10:")))
        if replay["source"]!=y["gold"] or {y["first"],y["last"]}!={replay["source"],replay["own_old"]}:
            raise ValueError("gold")
        base=lookup[f"{b}|{dom}|00|{r}"][0]["prompt"].splitlines()
        lines=p["prompt"].splitlines()
        name=lookup[f"{b}|{dom}|00|0"][0]["prompt"].splitlines()[7].split("does ")[1].split()[0]
        idx=[i for i in range(1,7) if base[i].endswith("to "+name+".")]
        if len(idx)!=2:
            raise ValueError("recipient")
        expected=base.copy()
        for i,j in zip(idx,idx[::-1]):
            expected[i]=base[j if tc[0]=="1" else i][:5]+base[j if tc[1]=="1" else i][5:]
        if lines!=expected:
            raise ValueError("nonlocal change")


def freeze():
    items=list(design())
    check(items)
    OUT.mkdir(exist_ok=False,parents=True)
    ROOT.mkdir(exist_ok=False)
    files={}
    for f,rows in zip(("prompts","labels"),zip(*items)):
        path=ROOT/(f+".jsonl")
        d.atomic_jsonl(path,list(rows))
        files[path.name]=digest(path)
    models={m:digest(parent.PANEL/m/"manifest.json") for m in ("llama","qwen25")}
    code={x:digest(Path(__file__).with_name(x+".py")) for x in ("acl2027_local_swap",
          "acl2027_perspective_cross","analyze_acl2027_perspective_cross","score_acl2027_dual_person_ownership")}
    (OUT/"protocol.json").write_text(json.dumps(dict(rules=RULES,models=models,files=files,code=code),indent=2))


def verified():
    protocol=json.loads((OUT/"protocol.json").read_text())
    for x,h in protocol["code"].items():
        if digest(Path(__file__).with_name(x+".py"))!=h:
            raise ValueError("code drift")
    for f,h in protocol["files"].items():
        if digest(ROOT/f)!=h:
            raise ValueError("item drift")
    items=list(design())
    check(items)
    for f,rows in zip(("prompts","labels"),zip(*items)):
        if list(map(json.loads,(ROOT/(f+".jsonl")).read_text().splitlines()))!=list(rows):
            raise ValueError("design drift")
    return protocol,items


def run(m):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    protocol,items=verified()
    src=parent.PANEL/m/"manifest.json"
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
    for i in range(0,len(items),8):
        for r in range(2):
            if len(set(widths[i+r:i+8:2]))!=1:
                raise ValueError("length")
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
