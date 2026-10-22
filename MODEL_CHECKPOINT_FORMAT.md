# Paired checkpoint format and replay

Each `Pass6_Pair_S<base>_F<fold>.zip` is a standalone private model bundle under 8 MiB. Extract one and use the replay instructions here. It contains the original frozen CNN fold state, both compact branch states, the original fit/validation/test indices, probabilities and labels, per-fit histories/status, exact source, pinned requirements and `PAYLOAD_MANIFEST.json`.

With the pinned dependencies installed, run `python src/replay_pair.py --arm H1 --input64 normalized_input.npy --output H1_probabilities.npy` from the extracted bundle root; substitute A1 for the trained attention-disabled control. The input must be float32 `(N,64,64,1)` in 0–1. The original 28-pixel study tensor uses OpenCV INTER_LINEAR resize to 64 followed by division by 255. Raw external images require a justified matching preprocessing pipeline.

All 50 models were independently restored on their exact outer-test rows after training. A separately extracted standalone bundle replayed both branches byte-exactly on saved inner-validation images. Full dataset/controls and original Pass5 source/checkpoints are in the recovered Pass5 parts. No checkpoint requires a public model repository or paid resource.

These models predict operational handwriting-image labels, not clinical diagnoses. Use the complete mean-over-seeds result as the experimental headline; do not select a model because its outer-test score is best. No deployment model selection is prescribed by this package.
