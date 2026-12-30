# Diagnostic addition, not a revision of the primary test

During collection, the first 112 views were only 16/112 correct, despite valid
numeric outputs and verified arithmetic. This was unexpected relative to the
previous one-step task. Preserve all primary rows, masks/probes and splits.

Before examining probe results, add one bounded **post-hoc diagnostic** on the
first eight discovery views (one skeleton/initialization, both order/query bits
and languages), not on selected test failures:

1. Compare native whole-prompt forward to native cache-split forward.
2. Collapse each register's three additions to one equivalent addition, keeping
   its relative order with multiplication. Four updates instead of eight;
   verify the same reference final answer by the interpreter.
3. Ask only the queried register's equivalent direct modular expression,
   removing variable tracking and distractor statements.

No thinking-mode change, model training, new mask or rerun of the primary test.
This diagnoses task/execution difficulty. Its eight views are NOT independent
quality evidence and must not be substituted for the 320-view primary result.
Use the same GPU sequentially, after collection, within the total one-hour cap.
