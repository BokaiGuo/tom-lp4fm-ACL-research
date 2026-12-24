"""Exploratory paired, bidirectional residual transplants at fixed boundaries."""
import argparse
import json
from pathlib import Path
from itertools import product
import acl2027_perspective_cross as d


def pairs():
    for base, role in product(range(6),"FJ"):
        def key(w, tail):
            return f"{base}|{w}|{role}|{tail}"
        for order in ("AB","BA"):
            for slot in (1,3):
                tail = f"verify|{slot}-access-0-{order}"
                yield "story", "access" if slot==1 else "stable_access", key("X",tail), key("Y",tail)
        for m in (0,1):
            tail = "direct|"+str(m)
            yield "story","stable_color",key("X",tail),key("Y",tail)
            yield "query","selection" if role=="J" else "stable_selection",key("Y",tail),key("Z",tail)
        for w in "XYZ":
            yield "key","remap",key(w,"direct|0"),key(w,"direct|1")


def encode(tok, prompt, site):
    text = d.model_prefix(tok,prompt)
    marker = {"story":"\nStatement:" if "\nStatement:" in prompt else "\nWhich locker",
              "query":"\nLocker key:", "key":"\nGive just the color."}[site]
    boundary = text.index(marker)+1
    enc = tok(text,add_special_tokens=False,return_offsets_mapping=True)
    indices = [i for i,(a,b) in enumerate(enc.offset_mapping) if a<boundary<=b]
    if len(indices)!=1 or enc.offset_mapping[indices[0]][1]!=boundary:
        raise ValueError("boundary merges into next segment")
    return enc.input_ids,indices[0]


def run(folder,out):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    meta=json.loads((folder/"manifest.json").read_text())
    path=Path(meta["model"])
    for f,h in meta["files"].items():
        if d.digest(path/f)!=h:
            raise ValueError("checkpoint drift")
    prompts,labels=d.prepare()
    p={x["row_id"]:x["prompt"] for x in prompts}
    y={x["row_id"]:x for x in labels}
    if meta["script"]!=d.digest(Path(d.__file__)):
        raise ValueError("generator drift")
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    work=[]
    for site,kind,a,b in pairs():
        ids,pos=encode(tok,p[a],site)
        donor,j=encode(tok,p[b],site)
        if pos!=j or ids[pos:]!=donor[pos:] or ids==donor:
            raise ValueError(("unmatched suffix",a,b))
        if (y[a]["gold"]==y[b]["gold"]) != kind.startswith("stable"):
            raise ValueError("wrong contrast")
        menu=list("AB") if y[a]["stage"]=="verify" else d.COLORS
        options=[tok.encode(c,add_special_tokens=False) for c in menu]
        if any(len(t)!=1 for t in options) or len(set(map(tuple,options)))!=len(menu):
            raise ValueError(("token width",options))
        work.append((site,kind,a,b,ids,donor,pos,menu,[t[0] for t in options]))
    out.mkdir(parents=True,exist_ok=False)
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,
                                               device_map="cuda").eval()
    layer=len(model.model.layers)//2-1
    (out/"manifest.json").write_text(json.dumps(dict(meta,patch_script=d.digest(Path(__file__)),
                                                      layer_zero_based=layer),indent=2))
    rows=[]
    with torch.inference_mode():
        for site,kind,a,b,ids,donor,pos,menu,tokens in work:
            inputs=torch.tensor([ids,donor,ids,donor],device="cuda")
            def swap(module,args,output):
                h=output[0] if isinstance(output,tuple) else output
                h[2:,pos,:]=h[:2,pos,:].flip(0)
            def logits():
                return model(input_ids=inputs,use_cache=False,logits_to_keep=1).logits[:,-1,tokens].float()
            clean=logits()
            handle=model.model.layers[layer].register_forward_hook(swap)
            try:
                scores=logits()
            finally:
                handle.remove()
            if not torch.equal(clean[:2],scores[:2]) or not torch.equal(clean[:2],clean[2:]):
                raise ValueError("clean path mismatch")
            if not torch.isfinite(scores).all():
                raise ValueError("nonfinite")
            rows.append(dict(site=site,kind=kind,a=a,b=b,pos=pos,menu=menu,
                             gold=[y[a]["gold"],y[b]["gold"]],logits=scores.tolist()))
    d.atomic_jsonl(out/"paired.jsonl",rows)
    print(len(rows))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("folder",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    run(args.folder,args.out)
