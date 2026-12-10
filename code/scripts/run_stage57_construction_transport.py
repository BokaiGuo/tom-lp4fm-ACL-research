#!/usr/bin/env python3
"""Run layerwise final-token construction transport with frozen controls.

All behavioral margins are measured at the complete model output. Intermediate
activations are used only to define and apply the transport intervention.
"""
from __future__ import annotations
import argparse, csv, json, random, sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_same_length_patching import _answer_token_ids, _backbone_model, _decoder_layers, _encode, _layer_index, _load_model, _module_weight
from run_stage20_readout_subspace_interventions import _stable_seed

CHANNELS = ("queried_belief", "reality", "other_agent", "object_distractor")

def read_jsonl(path):
    with open(path, encoding="utf-8") as h: return [json.loads(x) for x in h]

def prompt_from(row, key): return row[f"stage57_{key}_prompt"]

def capture(model, tokenizer, device, prompt, layer):
    encoded = _encode(tokenizer, prompt, device)
    module = _decoder_layers(model)[_layer_index(layer, len(_decoder_layers(model)))]
    captured = {}
    def hook(_m, _i, output):
        hidden = output[0] if isinstance(output, tuple) else output
        captured["hidden"] = hidden[0, -1, :].detach().cpu().float()
    handle = module.register_forward_hook(hook)
    with torch.inference_mode():
        outputs = _backbone_model(model)(
            **encoded, output_hidden_states=False, use_cache=False
        )
    handle.remove()
    return captured["hidden"], outputs.last_hidden_state[0, -1, :].detach()

def score(model, tokenizer, device, prompt, layer, delta=None):
    encoded = _encode(tokenizer, prompt, device)
    module = _decoder_layers(model)[_layer_index(layer, len(_decoder_layers(model)))]
    holder = {}
    def hook(_m, _i, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if delta is not None:
            patched = hidden.clone()
            patched[:, -1, :] = patched[:, -1, :] + delta.to(device=patched.device, dtype=patched.dtype)
            if isinstance(output, tuple): return (patched, *output[1:])
            return patched
        return output
    handle = module.register_forward_hook(hook)
    with torch.inference_mode(): outputs = _backbone_model(model)(**encoded, output_hidden_states=False, use_cache=False)
    handle.remove()
    hidden = outputs.last_hidden_state[0, -1, :]
    token_ids = _answer_token_ids(tokenizer, {"prompt": prompt, "candidate_answers_json": json.dumps({"queried_belief":"","reality":"","other_agent":"","object_distractor":""})})
    # token IDs are supplied from the manifest's candidate JSON in main; this function is replaced there.
    return hidden, token_ids

def channel_margins(model, tokenizer, hidden, token_ids):
    head = model.lm_head
    weight = _module_weight(head)
    head_device = weight.device
    hook = getattr(head, "_hf_hook", None)
    execution_device = getattr(hook, "execution_device", None)
    if str(head_device) == "cpu" and execution_device is not None:
        head_device = torch.device(f"cuda:{execution_device}" if isinstance(execution_device, int) else execution_device)
    head_input = hidden.to(device=head_device, dtype=weight.dtype).unsqueeze(0)
    with torch.inference_mode():
        logits = head(head_input)[0].float()
    scores = {key: float(torch.log_softmax(logits, dim=-1)[token_id].item()) for key, token_id in token_ids.items()}
    return {c: scores[c] - sum(scores[x] for x in CHANNELS if x != c) / 3.0 for c in CHANNELS}

def random_delta(reference, execution_id, seed):
    g = torch.Generator(device="cpu"); g.manual_seed(_stable_seed(execution_id, seed))
    v = torch.randn(reference.numel(), generator=g); return v / v.norm().clamp_min(1e-12) * reference.norm()

def main():
    p=argparse.ArgumentParser(); p.add_argument("--manifest",required=True); p.add_argument("--model",required=True); p.add_argument("--output-dir",required=True); p.add_argument("--max-groups",type=int); p.add_argument("--resume",action="store_true"); p.add_argument("--device-map",default="auto"); p.add_argument("--dtype",default="float16"); p.add_argument("--max-memory",default="0=12GiB,cpu=48GiB"); p.add_argument("--offload-folder",default=""); p.add_argument("--seed",type=int,default=5701); args=p.parse_args()
    rows=read_jsonl(args.manifest); groups=rows[:args.max_groups] if args.max_groups else rows
    out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True); partial=out/"stage57_transport_effects.partial.csv"; final=out/"stage57_transport_effects.csv"
    done=set(); records=[]
    if args.resume:
        for f in (final,partial):
            if f.exists():
                with f.open(encoding="utf-8",newline="") as h: records=list(csv.DictReader(h))
                done={r["transport_group_id"]+"__"+r["layer"] for r in records}; break
    model, tokenizer, device = _load_model(SimpleNamespace(model=args.model, device="auto", device_map=args.device_map, dtype=args.dtype, max_memory=args.max_memory, offload_folder=args.offload_folder, load_in_8bit=False, load_in_4bit=False, no_direct_device_load=False))
    for par in model.parameters(): par.requires_grad_(False)
    # Same-item shuffled source is deterministic within pressure/predicate/length strata.
    by_stratum={}
    for r in rows: by_stratum.setdefault((r["pressure_type"],r["context_target_tokens"],r["stage57_predicate"]),[]).append(r)
    for idx,row in enumerate(groups,1):
        key0=row["transport_group_id"]
        pool=by_stratum[(row["pressure_type"],row["context_target_tokens"],row["stage57_predicate"])]
        shuffled=pool[(pool.index(row)+1)%len(pool)]
        for layer in json.loads(row["stage57_layers"]):
            key=key0+"__"+str(layer)
            if key in done: continue
            target_prompt=prompt_from(row,"target")
            target_h,target_final_h=capture(model,tokenizer,device,target_prompt,layer)
            source_h,source_final_h=capture(model,tokenizer,device,prompt_from(row,"source"),layer)
            wrong_h,_=capture(model,tokenizer,device,prompt_from(row,"wrong"),layer)
            shuffled_h,_=capture(model,tokenizer,device,prompt_from(shuffled,"source"),layer)
            token_ids=_answer_token_ids(tokenizer,row)
            baseline=channel_margins(model,tokenizer,target_final_h,token_ids)
            source_margin=channel_margins(model,tokenizer,source_final_h,token_ids)["other_agent"]
            aligned_delta=source_h-target_h; shuffled_delta=shuffled_h-target_h; wrong_delta=wrong_h-target_h; random= random_delta(aligned_delta,key,args.seed)
            controls={"aligned":aligned_delta,"item_shuffled":shuffled_delta,"wrong_channel":wrong_delta,"norm_matched_random":random,"zero":torch.zeros_like(aligned_delta)}
            for control,delta in controls.items():
                encoded=_encode(tokenizer,target_prompt,device); module=_decoder_layers(model)[_layer_index(layer,len(_decoder_layers(model)))]
                def hook(_m,_i,output,delta=delta):
                    hidden=output[0] if isinstance(output,tuple) else output; patched=hidden.clone(); patched[:,-1,:]=patched[:,-1,:]+delta.to(device=patched.device,dtype=patched.dtype); return (patched,*output[1:]) if isinstance(output,tuple) else patched
                h=module.register_forward_hook(hook)
                with torch.inference_mode(): outputs=_backbone_model(model)(**encoded,output_hidden_states=False,use_cache=False)
                h.remove(); post_h=outputs.last_hidden_state[0,-1,:]; post=channel_margins(model,tokenizer,post_h,token_ids)
                records.append({"transport_group_id":key0,"crossed_item_id":row["crossed_item_id"],"pressure_type":row["pressure_type"],"predicate":row["stage57_predicate"],"length":row["context_target_tokens"],"layer":layer,"control":control,"target_baseline_margin":baseline["other_agent"],"source_margin":source_margin,"post_margin":post["other_agent"],"margin_gain":post["other_agent"]-baseline["other_agent"],"transport_error":abs(post["other_agent"]-source_margin),"argmax_channel":max(post,key=post.get),"argmax_success":int(max(post,key=post.get)=="other_agent"),"aligned_norm":float(aligned_delta.norm()),"control_norm":float(delta.norm())})
            if idx%5==0:
                with partial.open("w",encoding="utf-8",newline="") as h:
                    w=csv.DictWriter(h,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
        print(f"stage57 group {idx}/{len(groups)}",flush=True)
    with final.open("w",encoding="utf-8",newline="") as h:
        w=csv.DictWriter(h,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    (out/"stage57_runner_decision.json").write_text(json.dumps({"decision":"stage57_real_transport_scoring_complete","n_groups":len(groups),"n_rows":len(records),"controls":list({r["control"] for r in records}),"layers":[-8,-4,-1],"response_reference":"complete_model_output","intervention_object":"final_token_activation_at_named_layer"},indent=2)+"\n")
if __name__=="__main__": main()
