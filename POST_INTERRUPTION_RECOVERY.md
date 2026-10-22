# Post-interruption recovery and evidence distinctions

All 50 full fits finished before the temporary workspace reset. The original controller completion was observed at 2026-10-22 07:21 UTC with 25 completed pairs and 6154.863356935 controller wall seconds. Each paired ZIP had been saved. No fits were repeated after recovery.

The reset removed unsaved derived analysis, reports, figures and pre-reset QC logs. The 25 authentic paired ZIPs, the pre-outcome source checkpoint and all 12 original-data recovery parts were restored from their saved versions. Every paired archive passed CRC and its complete payload-manifest checks. All original locked training/core source hashes match. The original 302 Pass5 payloads still survive byte-identically. The reconstructed original-data container has the same previously verified new digest, distinct from the unavailable historical ZIP container digest.

The statistical analyzer and accepted statistics were recovered byte-identically from the source checkpoint saved before aggregate outcomes were inspected. Later independent checks, report interpretation, figure-label layout and packaging refinements were restored from the visible execution log; their exact differences from the saved source checkpoint are in provenance/source_restoration_diffs.patch. These do not change fitted models, predictions, fixed folds, hyperparameters or statistical estimands. The rebuilt progress/completion wrappers derive from all25 authentic pair statuses; they are explicitly reconstructed wrappers, not recovered originals.

Derived analysis, independent model readback QC, figures and current-runtime inference measurements are regenerated replacements. The regenerated analysis-lock file is annotated accordingly; it is not passed off as the lost first pre-outcome analysis-lock byte stream. The original immutable training lock is authentic and unchanged. The new independent validation reruns all50 model restorations and numerical checks. Primary results are compared against the fully observed pre-reset values. Current inference costs are new measurements on the restoration runtime; original per-fit costs remain authentic in saved statuses. Original reported pre-reset latencies are not substituted for newly measured costs.

Earlier 10 original unit tests, 357 numerical checks, five new unit tests, the disposable paired two-epoch smoke and the standalone paired-checkpoint replay were observed as passing before the reset; their original temporary QC logs were lost. They are historical Work-log evidence, not invented recovered raw artifacts. The training lock retains its original test/smoke hash references. Newly regenerated unit-test, statistical and model-readback evidence is separately supplied. No smoke fitting was repeated. The complete trained checkpoint and prediction evidence remains authentic.

Changed nontraining source files relative to the saved checkpoint:
- src/figures_pass6.py
- src/independent_replication_qc.py
- src/package_final.py
- src/write_final_reports.py
