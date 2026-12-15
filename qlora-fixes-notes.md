# Fixing QLoRA: LoftQ, QA-LoRA, LQ-LoRA

Study notes, continuing from the QLoRA notes. Each method targets a specific QLoRA defect.

## 1. Which defect each method fixes

| QLoRA defect | Fix | Core idea |
|---|---|---|
| Quantization error is permanent, and the model starts degraded because B = 0 | **LoftQ**, **LQ-LoRA** | Initialize A and B so that Q + BA ≈ W, using SVD on the quantization residual |
| Merging the adapter into 4-bit W loses accuracy | **QA-LoRA** | Group-wise asymmetric quantization plus input pooling, so the adapter folds into the zero-points |
| One fixed quantization setting everywhere | **LQ-LoRA** | Data-aware decomposition and a per-matrix bit budget |

## 2. LoftQ: fix the starting point

**Defect it targets.** In QLoRA the model uses the quantized weights Q, and the adapter starts at B = 0. So at step 0 the network computes x·Q, not x·W. The error W − Q is large, especially at 2-3 bits, and fine-tuning must spend effort undoing damage instead of learning the task.

**Idea.** Since A and B can be initialized freely, choose them to absorb the quantization error:

```
min over Q, A, B   ‖ W − Q − A·B ‖_F       (Q constrained to be a quantized matrix)
```

Solved by alternating two steps, starting from A = B = 0:

```
repeat T times:
    Q ← quantize( W − A·B )               # quantize what the adapter does not cover
    A, B ← rank-r SVD of ( W − Q )        # adapter captures the residual
        (U Σ Vᵀ ≈ W − Q  →  A = U_r √Σ_r,  B = √Σ_r V_rᵀ)
```

The rank-r SVD is the best possible rank-r approximation of the residual (Eckart–Young). Quantizing W − AB, rather than W, lets Q spend its limited levels on the part the adapter cannot represent. Then A and B are trained with Q frozen, as in QLoRA. Typically T is small (1-5).

**Limits.**

- The objective is weight-space error, not output error. A small ‖W − Q − AB‖ does not guarantee a small error in x·W, because inputs are not uniform across channels.
- It costs an SVD per weight matrix as preprocessing.
- The gain depends on how much low-rank structure the residual has.

### Demo results (NF4, 1024×1024 matrix, rank 16)

Relative weight error ‖W − Q − AB‖ / ‖W‖ at step 0:

| Init | Gaussian | Synthetic structured |
|---|---|---|
| QLoRA (B = 0) | 0.0920 | 0.1395 |
| LoftQ, T = 1 | 0.0879 (4.4% lower) | 0.1300 (6.8% lower) |
| LoftQ, T = 3 | 0.0848 (7.8% lower) | 0.1238 (11.2% lower) |
| LoftQ, T = 5 | 0.0834 (9.3% lower) | 0.1210 (13.2% lower) |

What this shows and does not show:

- The mechanism works: error falls with every iteration and starts below QLoRA's. Most of the gain comes in the first 2-3 iterations.
- A noise-like residual still gives about 9% improvement, more than expected, because the top singular values of a random matrix are larger than average.
- The "structured" matrix is synthetic (Gaussian plus a low-rank component plus outlier columns). Its structure mostly lives in W, not in the quantization residual, so it is a weak test.
- This is 4-bit. LoftQ's biggest reported wins are at 2-3 bits, where QLoRA's initial error is large. That was not tested.
- The metric is weight-space only. No output error or downstream task was measured.

## 3. QA-LoRA: fix merging

**Defect it targets.** After QLoRA training you have 4-bit Q plus a 16-bit adapter. To deploy fully quantized you must merge, and merging BA into Q gives a 16-bit matrix that then needs re-quantizing, which adds error. Without merging, inference runs a 4-bit base plus a separate bf16 adapter.

**Why QLoRA cannot merge cleanly.** Two separate blockers:

1. **The quantizer has nowhere to put an additive shift.** NF4 decodes w = c · level, with a per-block scale c and no zero-point. A scale multiplies, so it cannot shift positive and negative weights in the same direction. A zero-point can.
2. **The adapter's shifts are per weight, not per group.** For one output neuron the adapter adds Σ xᵢ·δᵢ with δᵢ = (AB)ᵢⱼ. That equals adding δᵢ to each weight wᵢ, and the δᵢ are all different. A different shift per weight cannot be stored by one parameter per group.

**The fix has two halves of one trick.**

1. **Group-wise asymmetric quantization.** Every L weights along the input dimension share one scale α and one zero-point β, so w = α(q − β). This is plain INT4 with zero-points, not NF4.
2. **Average-pool the adapter's input over the same groups.** The adapter does not see x directly. It sees x'_g, the mean of x over group g. Its output is Σ_g x'_g · (AB)_{g,j}, which is the same as giving every weight in group g one shared shift δ_g = (AB)_{g,j} / L.

**Absorbing the shift.** A constant shift to a group is exactly what a zero-point represents:

```
w + δ = α(q − β) + δ = α( q − (β − δ/α) )     →   β_new = β − δ/α
```

The integers q do not change, α does not change, and the adapter product AB is never converted to INT4. Only the float β values are edited, and the adapter disappears after the merge.

**Shapes.**

```python
x_pooled = x.reshape(batch, D_in // L, L).mean(dim=-1)   # (batch, D_in/L)
y = x @ dequant(W_q) + scale * (x_pooled @ A @ B)        # A: (D_in/L, r), B: (r, D_out)
```

α and β have shape (D_in/L, D_out), and so does AB. The shapes match entry for entry, so every entry of AB has exactly one β to land in. In vanilla QLoRA, AB is (D_in, D_out), which has L times more entries than β, so nothing can absorb it.

### Worked example (one output neuron, 4 weights, L = 2)

Every weight is stored as an integer q and decoded as w = α(q − β).

| | Group 1 | | Group 2 | |
|---|---|---|---|---|
| weight | w1 | w2 | w3 | w4 |
| stored q | 10 | 6 | 12 | 9 |
| group α, β | 0.5, 8 | 0.5, 8 | 0.25, 8 | 0.25, 8 |
| decoded w | 1.0 | −1.0 | 1.0 | 0.25 |

Input x = [2, 4, 1, 3]. Base output: 2·1.0 + 4·(−1.0) + 1·1.0 + 3·0.25 = −0.25.

**Plain QLoRA problem.** Suppose the adapter wants per-weight nudges δ = [+0.1, −0.2, +0.3, +0.05]. Merged, w1 would be 1.1, but group 1's grid has steps of α = 0.5, so 1.1 is not on it. Rounding back gives 1.0 and the +0.1 vanishes.

**QA-LoRA.** Pool the input per group: x_pooled = [mean(2,4), mean(1,3)] = [3, 2]. Say AB gives [0.2, 0.3]. Adapter output: 3·0.2 + 2·0.3 = 1.2. Per-weight shifts: δ₁ = 0.2/2 = 0.1 and δ₂ = 0.3/2 = 0.15. Check: (2+4)·0.1 + (1+3)·0.15 = 1.2.

**Absorb into β.** β₁ = 8 − 0.1/0.5 = 7.8 and β₂ = 8 − 0.15/0.25 = 7.4. Decoding with the same integers q:

| | w1 | w2 | w3 | w4 |
|---|---|---|---|---|
| q (unchanged) | 10 | 6 | 12 | 9 |
| new w | 0.5·(10−7.8) = 1.1 | 0.5·(6−7.8) = −0.9 | 0.25·(12−7.4) = 1.15 | 0.25·(9−7.4) = 0.4 |
| old w + δ | 1.0 + 0.1 | −1.0 + 0.1 | 1.0 + 0.15 | 0.25 + 0.15 |

**Final output check.** Merged: 2·1.1 + 4·(−0.9) + 1·1.15 + 3·0.4 = 0.95. Before merging: base (−0.25) + adapter (1.2) = 0.95. Identical.

### Why the merged output equals base plus adapter

For one group with inputs x₁..x_L, weights wᵢ and adapter number c:

```
unmerged:  Σ wᵢ·xᵢ + (Σ xᵢ / L)·c  =  Σ xᵢ · ( wᵢ + c/L )
merged:    Σ wᵢ'·xᵢ with wᵢ' = wᵢ + c/L  =  Σ xᵢ · ( wᵢ + c/L )
```

This is the distributive law, and it works only because the shift is the same for every weight in the group, so it can be pulled out of the sum. That is why pooling is required.

It can differ in practice only through: mismatched pooling and quantizer groups, rounding when storing β in fp16, and different accumulation precision. Note that merged equals base plus adapter, not equal to the original base model.

### Choosing the group size L

L is a free setting, not derived from anything. The only requirement is that the quantizer and the pooling use the same L. The division by L comes from the average.

| L | Effect |
|---|---|
| 1 | Pooling does nothing, but every weight has its own α and β, which costs more storage than 4-bit saves |
| small (e.g. 32) | Better quantization accuracy and a more expressive adapter, but more α/β to store |
| large | Cheaper storage, but coarser quantization and a weaker adapter |
| D_in | One group: the adapter sees a single mean and can only shift all weights equally |

Typical values are 32 to 128.

**Cost of the method.** The adapter's input shrinks from D_in to D_in/L dimensions, so A has fewer rows and the adapter is less expressive.

## 4. LQ-LoRA: improve the decomposition

This section is a summary from my understanding of the paper and has not been worked through in depth yet.

Same family as LoftQ: W ≈ Q + L₁L₂, solved iteratively, then Q is frozen and L is trained. Two upgrades:

- **Data-aware:** the SVD minimizes a weighted error using a Fisher-information estimate, so important weights are approximated better than unimportant ones.
- **Mixed precision:** an integer linear program assigns different quantization configurations to different matrices under an overall bit budget (for example, averaging 2.5 bits).

**Limits.** More preprocessing complexity, and it needs gradient data to estimate Fisher information.

## 5. Related: AdaLoRA

Not a QLoRA fix. It targets LoRA's fixed rank: the same r is used for every layer even though some layers matter more. It parameterizes the update in an SVD-like form (P·Λ·Q) and prunes the least important singular values during training, so the rank budget goes where it helps. It sits naturally next to DoRA.

## 6. Quick recap

- **LoftQ:** alternate quantize(W − AB) and rank-r SVD of the residual, so training starts near the original weights.
- **QA-LoRA:** group-wise asymmetric INT4 plus input pooling over the same groups, so the adapter folds into the zero-points and the final model is pure INT4.
- **LQ-LoRA:** LoftQ-style decomposition with Fisher weighting and a per-matrix bit budget.
- **Why QLoRA cannot merge:** NF4 has no zero-point, and per-weight adapter shifts do not match per-group parameters.

## 7. Open items

- Work through LQ-LoRA in depth (Fisher-weighted SVD, the bit-allocation program).
- Run the LoftQ demo at 2-bit and on a real LLM weight matrix.
- DoRA and AdaLoRA.
