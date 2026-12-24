"""Within-story follow-up: general reminder, owner reminder, recency reminder."""
import argparse
from pathlib import Path
from collections import Counter,defaultdict
import json
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
import acl2027_perspective_cross as d
from analyze_acl2027_perspective_cross import parse,analyze

CUES={"baseline":"","general":"Consider the updates in this story. ",
      "owner":"Consider the updates this person received. ",
      "recent":"Consider the latest update this person received. "}


def experiment(folder,out):
    original=analyze(folder)
    path=Path(original["model"])
    manifest=json.loads((folder/"manifest.json").read_text())
    for file,h in manifest["files"].items():
        if d.digest(path/file)!=h:
            raise ValueError("model drift")
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,
                                              device_map="cuda").eval()
    eos=model.generation_config.eos_token_id
    eos=set(eos if isinstance(eos,list) else [eos])
    items=[]
    for p,y in d.design():
        if y["stage"]!="direct":
            continue
        for arm,cue in CUES.items():
            prompt=p["prompt"].replace("\nLocker key:", "\n"+cue+"Locker key:" if cue else "\nLocker key:")
            if cue:
                prompt=prompt.replace(cue+"Locker key:",cue.rstrip()+"\nLocker key:")
            items.append((arm,y,d.model_prefix(tok,prompt)))
    if len(items)!=288:
        raise ValueError("incomplete arms")
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    counts=defaultdict(Counter)
    paired=defaultdict(dict)
    with torch.inference_mode():
        for i in range(0,len(items),4):
            group=items[i:i+4]
            enc=tok([t for _,_,t in group],padding=True,add_special_tokens=False,return_tensors="pt").to("cuda")
            gen=model.generate(**enc,max_new_tokens=16,do_sample=False,pad_token_id=tok.pad_token_id)
            for (arm,y,t),seq in zip(group,gen[:,enc.input_ids.shape[1]:].tolist(),strict=True):
                text=tok.decode(seq,skip_special_tokens=True)
                cut=eos.isdisjoint(seq)
                color=None if cut else parse("direct",text)
                origin=next((r for r in ("source","peer","own_old","peer_old","unseen","reality")
                             if y["table"][y[r]]==color),"unknown")
                counts[arm][origin]+=1
                k=y["row_id"]
                paired[k][arm]=origin
                rows.append(dict(row_id=k+"|"+arm,prefix=t,ids=seq,text=text,cut=cut,origin=origin))
    d.atomic_jsonl(out/"scores.jsonl",rows)
    transitions={}
    for a,b in (("baseline","general"),("baseline","recent"),("owner","recent"),("general","owner")):
        transitions[a+"-"+b]=Counter(v[a]+"->"+v[b] for v in paired.values())
    joint={arm:sum(v[arm]==paired[k.replace("|F|","|J|")][arm]=="source"
                   for k,v in paired.items() if "|F|" in k) for arm in CUES}
    result=dict(counts=counts,joint=joint,transitions=transitions,model=manifest["model"],
                script=d.digest(Path(__file__)),parent=d.digest(folder/"manifest.json"),
                scores=d.digest(out/"scores.jsonl"))
    (out/"summary.json").write_text(json.dumps(result,indent=2))
    print(counts,joint)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("folder",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    experiment(args.folder,args.out)
