# Replay validation policy

This policy was fixed after a six-refresh pilot on Direct/ODE seed 20260909 and before the complete refresh audit. It was not a prespecified original training criterion. The stricter initial pilot checks and failed checks remain in pilot/, pilot_threads1/, and calibration/.

The original dense plans were not saved. New dense plans are post-hoc recomputations from the saved pre-refresh encoder EMA, original training data, normalization, configuration, and solver source. They must never be described as recovered original dense arrays or as an exact replay of model training.

Exact checks require unchanged input bindings, source/reference order, candidate graph and candidate indices, iteration count, and source-admission mask. Endpoint distributions are compared by reference index, ignoring zero-probability padding and the order of tied entries. Their maximum row total variation and maximum endpoint probability difference must each be at most 0.001, corresponding to 0.1 percentage point of normalized probability. Row mass uses relative tolerance 0.0001 and absolute tolerance 1e-9; effective-neighbor counts use relative tolerance 0.0001 and absolute tolerance 1e-5. Both the original strict checks and the declared diagnostic agreement checks are reported.

The probability threshold is tied to the planned one-decimal-percent presentation of retained mass. It does not prove that an unsaved historical tail is identifiable from the sparse plan, or bound every possible descriptor change. The source inputs, encoder state and solver reconstruction supply the provenance. Failed diagnostic agreement checks are excluded from validated pooled summaries and reported as failures. The policy is not widened after inspection of the full audit.

Statistics distinguish all source rows from accepted training rows and center-specific coverage. Top16 and top4 retention use the untruncated dense row mass as denominator. Descriptor shifts use training-normalized VO2, VCO2 and VE means with independently observed feature support. They are computational diagnostics, not clinical error or confidence.
