# Post-hoc paired Instruct--Base checkpoint contrast

This diagnostic uses the frozen typed-conflict manifest scored by
Qwen2.5-7B-Instruct and Qwen2.5-7B Base. For each of the same 30 worlds, it
computes the two-length averaged topology interaction for each prespecified
axis and subtracts Base from Instruct. It reports a 20,000-draw paired
world-cluster bootstrap interval, a 100,000-draw two-sided sign-flip p-value,
and Holm correction over the three axes.

The analysis is post-hoc and descriptive. A directional checkpoint difference
does not identify instruction tuning as its cause and does not establish model-
family transfer.
