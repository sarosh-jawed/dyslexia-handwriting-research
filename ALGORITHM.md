# Model algorithm and architecture

This note describes the models implemented in [`src/hybrid.py`](src/hybrid.py), the CNN in [`src/cnn_reference.py`](src/cnn_reference.py), and the matched training procedure in [`src/pair_train.py`](src/pair_train.py). The experiment settings are preserved in [`protocol.json`](protocol.json).

![CNN and spatial correction architecture](figures/Architecture/model_architecture.svg)

Download the [vector PDF](figures/Architecture/model_architecture.pdf) or [high-resolution PNG](figures/Architecture/model_architecture.png) for presentations.

## Classification task

The input is one grayscale handwriting image, resized to 64 by 64 pixels and normalized to the range 0 to 1. The three recorded labels are **Corrected**, **Normal**, and **Reversal**. These are image categories, not clinical diagnoses.

## Step-by-step algorithm

1. **Keep the original CNN fixed.** Load the verified CNN checkpoint for the selected fold. Preserve all convolutional layers, BatchNorm state, dense layers and the original classifier. The CNN has four convolution, BatchNorm, ReLU and max-pooling blocks.
2. **Extract spatial features.** Read the 8 by 8 by 128 tensor after CNN block 3. The original CNN simultaneously continues through block 4, flattening and its dense classifier, producing the three original class logits.
3. **Create tokens.** Reshape the spatial feature map into 64 tokens with 128 values each. Project each token to 64 values and add a learned positional embedding.
4. **Run the matched attention condition.** Apply layer normalization and a single four-head self-attention operation. H1 adds that attention update back to its tokens. A1 multiplies the update by zero before the addition. A1 keeps the remaining trainable spatial branch, including its position embedding and feed-forward network.
5. **Read the spatial map.** After a residual feed-forward block with hidden width 128, reshape the tokens to 8 by 8 by 64. Average-pool locally with a 2 by 2 window, giving 4 by 4 by 64. Flatten, apply a 64-unit GELU layer, dropout and a three-unit correction layer.
6. **Fuse the two paths.** Learn one scalar gate, initially sigmoid(g) = 0.1. Multiply the three correction logits by the gate and add them to the frozen CNN logits. Apply softmax to produce the final three probabilities.

During training, both paths receive the same crop-preserving shifts of at most two pixels. The augmentation is disabled for validation and test predictions.

## Algorithm 1. Forward pass

```text
Input: image x, saved CNN fold k, branch condition arm (H1 or A1)
If training: x = crop_preserving_translation(x, maximum_shift=2)

feature_map, dense_features = frozen_CNN_features_k(x)
cnn_logits = dense_features @ frozen_classifier_kernel + frozen_bias

tokens = Dense64(reshape(feature_map, [64, 128])) + learned_positions
attention_update = MultiHeadAttention4(LayerNorm(tokens))
if arm == H1: tokens = tokens + attention_update
if arm == A1: tokens = tokens + 0 * attention_update

tokens = LayerNorm(tokens + Dense64(Dropout(GELU(Dense128(LayerNorm(tokens))))))
spatial_map = reshape(tokens, [8, 8, 64])
spatial_map = AveragePool2D(spatial_map, pool_size=2)
correction = Dense3(Dropout(GELU(Dense64(flatten(spatial_map)))))

return softmax(cnn_logits + sigmoid(gate_logit) * correction)
```

The mathematical expression below summarizes the final fusion. Dropout operates during fitting and is disabled for evaluation. The original CNN is always evaluated with its saved, frozen weights.

## Fusion equation

Let `z_cnn(x)` denote the pre-softmax logits from the frozen CNN and let `delta(x)` denote the learned three-logit correction. The model predicts:

```text
probabilities(x) = softmax(z_cnn(x) + sigmoid(g) * delta(x))
```

For H1, the token update is `tokens + attention(layer_norm(tokens))`. For A1, it is `tokens + 0 * attention(layer_norm(tokens))`. Both proceed through the same feed-forward and spatial readout layers. This is a trained attention-disabled comparison, not an inference-only masking test.

## Matched experiment

The study contains 6,563 fixed images across five pre-established outer folds. The new attention replication fits **H1** and **A1** for each of five predefined base seeds (1,042; 2,042; 3,042; 4,042; 5,042) on every fold, giving 25 matched pairs and 50 branch fits. The original saved CNN is not retrained. Matching uses the same fold membership, initialization, optimization settings and inner-validation stopping rule. Outer-fold predictions are evaluated after each paired fit is complete.

The training procedure uses Adam (learning rate 0.001, clip norm 1), batch size 64, up to 40 epochs, and early stopping on inner-validation loss. See the protocol and reproduction guide for the exact seed offsets and stopping settings.

## Recorded comparison

| Model | Pooled accuracy | Mean fold macro-F1 |
| --- | ---: | ---: |
| Verified CNN | 90.1569% | 0.901142 |
| H1, original Pass 5 run | 91.4978% | 0.914773 |
| H1, Pass 6 five-seed mean | 91.2692% | 0.912651 |
| A1, Pass 6 five-seed mean | **91.5709%** | **0.915581** |

The additional spatial branch improved the fixed-fold result relative to the saved CNN. A1 outperformed H1 across all five seed-level averages, so this study does **not** establish that self-attention caused the improvement. The Normal class lost recall, and the added branch increased parameter count and CPU inference latency. These are fixed-dataset research results, not evidence of generalization to independent writers or clinical settings.

## Code locations

- [`src/hybrid.py`](src/hybrid.py) builds H1 and A1 and implements the gate and logit fusion.
- [`src/cnn_reference.py`](src/cnn_reference.py) defines the reference CNN and crop-preserving translation layer.
- [`src/pair_train.py`](src/pair_train.py) trains the matched fold and seed pairs, verifies the fixed CNN, and saves predictions and checkpoints.
- [`src/run_replication.py`](src/run_replication.py) runs the locked pair schedule.
- [`src/analyze_replication.py`](src/analyze_replication.py) computes the paired statistical comparison.
- [`REPRODUCTION_GUIDE.md`](REPRODUCTION_GUIDE.md) describes how to reproduce the experiment with the separately retained private inputs and checkpoints.

No raw images or trained model checkpoints are included in this public-facing code package.
