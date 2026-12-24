"""Post-hoc exact display reversal, holding semantic chronology and query fixed."""
import sys
import json
from pathlib import Path
from collections import Counter
import numpy as np
from analyze_acl2027_time_owner_transfer import ROOT, OUT, replay_item, digest, exp, parse


def reverse(prompt):
    lines=prompt.splitlines()
    lines[1:7]=lines[1:7][::-1]
    return "\n".join(lines)


def design():
    rows=list(map(json.loads,(ROOT/"items.jsonl").read_text().splitlines()))
    exp.validate(rows)
    for x in rows:
        if not x["row_id"].endswith("|p"):
            continue
        prompts=[x["prompt"],reverse(x["prompt"])][::(-1 if x["reverse"] else 1)]
        for i,prompt in enumerate(prompts):
            if replay_item(dict(x,prompt=prompt))!=x["colors"] or prompt.splitlines()[1:7]!=sorted(prompt.splitlines()[1:7],reverse=bool(i)):
                raise ValueError("display pairing")
            yield dict(row_id=x["row_id"]+"|"+str(i),prompt=prompt,colors=x["colors"])


def run(m):
    from transformers import AutoTokenizer,AutoModelForCausalLM
    import torch
    protocol=json.loads((ROOT/"protocol.json").read_text())
    src=exp.PANEL/m/"manifest.json"
    if digest(ROOT/"items.jsonl")!=protocol["items"] or digest(src)!=protocol["models"][m]:
        raise ValueError("input drift")
    manifest=json.loads(src.read_text())
    path=Path(manifest["model"])
    if any(digest(path/f)!=h for f,h in manifest["files"].items()):
        raise ValueError("checkpoint drift")
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token=tok.eos_token
    rows=list(design())
    prefixes=[exp.d.model_prefix(tok,r["prompt"]) for r in rows]
    widths=[len(tok.encode(p,add_special_tokens=False)) for p in prefixes]
    if widths[::2]!=widths[1::2]:
        raise ValueError("width mismatch")
    dest=ROOT/("display_"+m)
    dest.mkdir(exist_ok=False)
    exp.d.atomic_jsonl(dest/"pairs.jsonl",rows)
    (dest/"plan.json").write_text(json.dumps(dict(script=digest(Path(__file__)),pairs=digest(dest/"pairs.jsonl"),
        parent=digest(ROOT/"protocol.json"),model=m,
        prediction="If the last displayed personal update wins, forward yields current and reverse yields own_old. First displayed predicts opposite.")))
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
                color=None if eos.isdisjoint(ids) else parse("direct",text)
                origin=next((s for s,v in r["colors"].items() if v==color),"unknown")
                scores.append(dict(row_id=r["row_id"],ids=ids,text=text,origin=origin))
            exp.d.atomic_jsonl(dest/"scores.jsonl",scores)
    summary={}
    for dom in ("file","locker"):
        a=np.array([r["origin"] for r in scores if "|"+dom+"|" in r["row_id"]]).reshape(24,2,2)
        trans=Counter(u+"->"+v for u,v in a.reshape(-1,2))
        acc=a=="source"
        diff=acc[:,:,0].mean(axis=1)-acc[:,:,1].mean(axis=1)
        draws=np.random.default_rng(418).integers(24,size=(10000,24))
        summary[dom]=dict(transitions=trans,correct=acc.sum(axis=(0,1)).tolist(),
             joint=acc.all(axis=1).sum(axis=0).tolist(),forward_minus_reverse_pp=100*diff.mean(),
             interval=np.percentile(diff[draws].mean(axis=1)*100,[2.5,97.5]).tolist())
    summary.update(plan=digest(dest/"plan.json"),scores=digest(dest/"scores.jsonl"))
    (OUT/("display_"+m+".json")).write_text(json.dumps(summary,indent=2))
    print(summary)


if __name__=="__main__":
    run(sys.argv[1])
