# COLING 2027 Stage 59: Cross-Checkpoint Typed-Arbitration Matrix

Stage 59 reuses the frozen 1,980-row Stage 48 manifest and analysis without
changing prompts, candidate strings, axes, directions, or thresholds. It scores
Qwen3-8B and Qwen2.5-7B Base, then combines them with the existing
Qwen2.5-7B-Instruct result.

The purpose is to separate two questions:

1. whether typed language-form by conflict-topology interactions transfer
   across the locally available Qwen checkpoints; and
2. whether the compound subadditivity residual transfers across checkpoints.

The second question already has a four-checkpoint frozen test, including
Llama-3.1-8B-Instruct. The Llama model copy is no longer present locally, so
Stage 59 must not be described as a four-model typed-axis survey. Per-axis
negative results remain visible; no direction or threshold is refit.
