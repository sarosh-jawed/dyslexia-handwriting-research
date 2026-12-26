# Implementation history and acknowledgments

The original experiment (Pass5) used a fixed CNN for each fold. The [payload manifest](provenance/original_Pass5_payload_manifest.json) records the 302 recovered files. The recovered archive was repacked, so its container checksum differs from that of the original archive.

The paired replication (Pass6) varied the [training seed](provenance/hybrid_seed_parameterization.diff) and kept the CNNs fixed. The [training record](provenance/replication_lock.json) and [analysis record](provenance/analysis_lock.json) describe those historical runs. After an interruption, the saved pairs were used to regenerate the analysis and figures. The [recovery record](POST_INTERRUPTION_RECOVERY.md) distinguishes restored files from regenerated outputs.

The [later experiments](revisions/icrest2027_r2_r3/README.md) added the held-out source evaluation and a reference CNN trained for each seed and fold. Their frozen configuration records the hashes of the original inputs, including the internal manifests.

For public use, the controller saves checkpoints locally. The private upload routine and report packaging scripts have been removed. The [fresh-run check](src/lock_protocol.py) verifies the local controller against its own digest and the other eight training files against the historical record. The original locks are preserved. The public index combines selected identity fields with the saved partition assignments.

## Acknowledgments

The study uses the handwriting image collection described by Isa, Rahimi, Ramlan and Sulaiman (2019). Sarosh Jawed used OpenAI ChatGPT and Codex for implementation, experiment execution, computational checks and drafting. The authors are responsible for the findings. No open-source license has been assigned.
