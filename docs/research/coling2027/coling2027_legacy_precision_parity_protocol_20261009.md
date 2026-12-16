# Legacy provenance factorial precision-parity rerun

Date frozen: 2026-10-09.  Research assets only.

The decisive legacy provenance boundary currently mixes Qwen 8-bit and Llama
float16 outputs. This rerun uses the already frozen 6,144-row provenance
factorial manifest, the same model revisions, exact input hash, and
unquantized bfloat16 for both models. No prompt, schema, vocabulary, subset,
or threshold may change.

The result is a sensitivity check for the already closed portability claim. It
cannot reopen a universal provenance law; it can only determine whether the
observed sign boundary is materially altered by precision.

Current state: the command path and dtype support are implemented in
`scripts/run_provenance_factorial_replication.py`, but execution is blocked by
the current runtime's missing CUDA device. No bf16 result is inferred from the
older 8-bit/fp16 tables.
