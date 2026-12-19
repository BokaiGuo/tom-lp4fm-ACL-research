# Option-free ToMi evaluation

Run the complete, resumable evaluation of first-order belief questions from a clean checkout. The runner downloads and verifies the official ToMi archive, downloads pinned model snapshots from Hugging Face or ModelScope, generates answers, maps answers using a frozen rule, and writes paired bootstrap results with run hashes.

The design evaluates 999 official ToMi test stories and 1,998 questions. It reports results for the 404 stories whose two people have different correct locations, the remaining 595 stories, and all 999 stories. The archived benchmark's story labels define the two report strata. They never enter model prompts.

## One-command run

Use Python 3.11 or newer and a CUDA GPU that supports BF16. Install a CUDA-enabled PyTorch build using the official PyTorch selector for the machine. Then run:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r scripts/tomi_option_free_eval/requirements.txt
python scripts/tomi_option_free_eval/run.py
```

The default command evaluates Qwen3-8B and OLMo-2-0425-1B. Qwen3 model files are checked against the exact SHA-256 manifest from the research checkpoint. The runner tries Hugging Face first and ModelScope if that download fails or does not match. It supports both safetensors and PyTorch `.bin` checkpoints, preferring safetensors when both are present. OLMo uses the frozen Hugging Face revision `a1847dff35000b4271fa70afc5db10fd29fedbdf`. Each resolved source and snapshot is recorded. Request access to gated models and set `HF_TOKEN` in the environment before running when required.

The default output folder is `runs/tomi_option_free_64tokens`. Each model is generated serially, and completed chunks survive interruption. Re-running the same command resumes matching outputs. A changed model revision, input, prompt, generation contract, or script refuses to reuse old output.

## Model and hardware options

Replace the defaults with one or more Hugging Face repositories or local model folders.

```bash
python scripts/tomi_option_free_eval/run.py \
  --model qwen=Qwen/Qwen3-8B#main \
  --model olmo=allenai/OLMo-2-0425-1B#a1847dff35000b4271fa70afc5db10fd29fedbdf
```

Use `--model NAME=/path/to/model` for a local snapshot. Its weight shards are fingerprinted. `--gpu-fraction` caps the memory requested for each GPU, and `--cpu-memory-gib` controls the CPU offload budget. Run `--preflight-only` to verify the dataset and target count before downloading any model.

Pass `--source modelscope` or `--source huggingface` to select one model hub. The default `auto` mode tries both sources and accepts Qwen3 only when every file in the frozen SHA-256 manifest matches.

If Hugging Face itself is unavailable but the Hugging Face mirror is reachable, set `HF_ENDPOINT=https://hf-mirror.com` before running. ModelScope is tried by default if the Hugging Face request fails.

The one-command replay defaults to the 64-token answer budget used by the extended ToMi run. An explicit token budget selects a correspondingly named output directory unless you supply `--output`:

```bash
python scripts/tomi_option_free_eval/run.py --max-new-tokens 32 --output runs/tomi_option_free_32tokens
```

## Offline replay

For offline analysis of a completed run, use Python and NumPy with the official ToMi ZIP and the original run directory:

```bash
python scripts/tomi_option_free_eval/run.py \
  --analyze-only /path/to/completed/run \
  --archive /path/to/tomi_balanced_story_types.zip \
  --output runs/tomi_offline_replay
```

Replay reads the model panel and token budget from the archived run. It verifies the input identity, chunk hashes, merged scores, and recorded provenance before writing a fresh report. The source directory is read-only during replay.

## Frozen evaluation contract

- The input is the official story and first-order question with the answer prefix. Demonstrations and answer options are omitted.
- Room names use the space-separated spelling used in the P104/P109 evaluation.
- Decoding is greedy with a 64-token budget by default. Generation stops at the model's EOS or any token that decodes to a newline, matching the scorer's first-line answer contract. `--max-new-tokens` changes the budget, and true budget exhaustion is recorded from generated token IDs.
- The first nonempty output line must contain exactly one full room name. Missing or ambiguous locations count as incorrect. A budget-limited answer with a unique full location is still scored.
- The paired primary outcome is both queried people answered correctly on a story. Per-question accuracy is secondary.
- The always-current rule is included as a shortcut baseline. Unknown answers are retained in the denominator. Sensitivity bounds assign unknown answers favorably and unfavorably.
- Bootstrap resampling is clustered by story, with 10,000 paired percentile draws and seed 13118.
- Results are exploratory. The runner sets `claim_eligible=false`.

## Outputs

- `run_plan.json` records models, revisions requested, sample counts, and archive hash.
- `NAME.snapshot.json` records the resolved model source, snapshot identifier, and file hashes.
- `NAME/progress.json` and `NAME/chunks/` preserve resumable raw generations and input/model/code hashes.
- `NAME/scores.jsonl` contains generated token IDs and decoded answers.
- `analysis.json` contains coverage, correctness, paired confidence intervals, unknown-answer bounds, and stratum results.
- `provenance.json` records each model's resolved identity and raw-output hash.

## Reproduction and licensing

The story archive is downloaded from the pinned upstream ToMi repository commit and checked against SHA-256 `d8389ecf09749b4a49c56752a8ce44afac8c3d363391b5c29c8fa7032613ece6`. See the upstream ToMi LICENSE for redistribution terms. The Hugging Face snapshot retains its model card license. Check each model's terms before redistribution. Model weights are downloaded locally and are never copied into the repository.

For a dataset-only smoke check, run `python scripts/tomi_option_free_eval/run.py --preflight-only`. Unit tests run with `python -m unittest discover -s scripts/tomi_option_free_eval/tests -v`.
