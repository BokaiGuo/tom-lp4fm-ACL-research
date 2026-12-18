# Hi-ToM story numbering diagnostic

Re-evaluate the 240 order-1 questions in the official Hi-ToM snapshot used in P137. Use the SFT checkpoint and container-name instruction from the archived run. Compare two fresh arms with identical row order and batch boundaries. The numbered arm reproduces the original rendering. The unnumbered arm strips the leading number and space from each story line while preserving all words, order, question, instruction, and answer prefix. Verify the new numbered arm against the same 240 rows in P137 as a secondary batch audit.

The primary outcomes are exact numeric answers, official-option mapping coverage, and gold accuracy. Use the existing mapper and paired story bootstrap with seed 13718. Record all rows and retain unmatched answers as errors. This exploratory comparison tests a presentation change identified after observing P137. Share code and aggregate results under the prior Hi-ToM redistribution boundary.
