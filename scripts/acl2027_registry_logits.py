"""Post-hoc same-prefix six-color readout; no visible multiple-choice menu."""
import json
import sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
import acl2027_registry_control as reg
from analyze_acl2027_registry_control import interval, WORLDS


def run(m):
    items=[(p,y) for p,y in reg.verify(m) if p["row_id"].split("|")[-1] in ("person","registry")]
    src=reg.old.parent.PANEL/m/"manifest.json"
    if reg.digest(src)!=json.loads((reg.old.OUT/"protocol.json").read_text())["models"][m]:
        raise ValueError("model identity")
    meta=json.loads(src.read_text())
    path=Path(meta["model"])
    if any(reg.digest(path/k)!=h for k,h in meta["files"].items()):
        raise ValueError("checkpoint drift")
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token=tok.eos_token
    colors=reg.d.COLORS
    options=[tok.encode(s,add_special_tokens=False) for c in colors for s in (c,c.title())]
    if len(set(map(tuple,options)))!=12 or any(len(s)!=1 for s in options):
        raise ValueError(("unequal aliases",options))
    prefixes=[reg.d.model_prefix(tok,p["prompt"]) for p,y in items]
    dest=reg.ROOT/("logits_"+m)
    dest.mkdir(exist_ok=False)
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,device_map="cuda").eval()
    rows=[]
    with torch.inference_mode():
        for i in range(0,len(items),8):
            inp=tok(prefixes[i:i+8],padding=True,add_special_tokens=False,return_tensors="pt").to("cuda")
            lp=model(**inp,logits_to_keep=1,use_cache=False).logits[:,-1].float().log_softmax(-1)
            scores=lp[:,[x[0] for x in options]].view(-1,6,2).logsumexp(-1)
            if not torch.isfinite(scores).all():
                raise ValueError("nonfinite")
            for (p,y),s in zip(items[i:i+8],scores.tolist(),strict=True):
                rows.append(dict(row_id=p["row_id"],logp=s,answer=colors[s.index(max(s))],gold=y["gold"]))
    reg.d.atomic_jsonl(dest/"scores.jsonl",rows)
    report=dict(model=m,colors=colors,tokens=options,script=reg.digest(Path(__file__)),
                protocol=reg.digest(reg.OUT/"protocol.json"),scores=reg.digest(dest/"scores.jsonl"))
    report.update(analyze(rows))
    (reg.OUT/("logits_"+m+".json")).write_text(json.dumps(report,indent=2))
    print(report)


def analyze(rows):
    idx={r["row_id"]:r for r in rows}
    if len(idx)!=len(rows) or len(idx)!=576:
        raise ValueError("coverage")
    report={}
    gaps={}
    for arm in ("person","registry"):
        gaps[arm]=[]
        correct=joint=time=display=0
        for b in range(36):
            x=[]
            for tc in WORLDS:
                r,s=[idx[f"{b}|{tc}|{i}|{arm}"] for i in (0,1)]
                x.append(r["answer"])
                correct+=r["answer"]==r["gold"]
                joint+=r["answer"]==r["gold"] and s["answer"]==s["gold"]
            t=(x[0]!=x[2])+(x[1]!=x[3])
            p=(x[0]!=x[3])+(x[1]!=x[2])
            gaps[arm].append((p-t)/2)
            time+=t
            display+=p
        report[arm]=dict(correct=correct,joint=joint,time=time,display=display,gap=interval(gaps[arm]))
    report["interaction"]=interval([a-b for a,b in zip(gaps["person"],gaps["registry"])])
    return report


if __name__=="__main__":
    run(sys.argv[1])
