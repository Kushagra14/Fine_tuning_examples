# QLoRA: Need, Mechanics, Math and Defects

Study notes for the LoRA → QLoRA → DoRA deep dive.

## 1. The problem QLoRA solves

LoRA freezes the base weights W₀ and trains a low-rank update:

```
W' = W₀ + (α/r)·B·A      B ∈ R^{d×r}, A ∈ R^{r×k}, r ≪ min(d,k)
```

Training memory has four parts:

| Component | Full fine-tune | LoRA |
|---|---|---|
| Weights | 2 bytes/param (bf16) | 2 bytes/param (still full) |
| Gradients | 2 bytes/param | tiny (adapters only) |
| Adam states (m, v, fp32 master copy) | ~12 bytes/param | tiny (adapters only) |
| Activations | depends on batch and sequence length | same |

LoRA removes the gradient and optimizer cost, which is the biggest part. But the frozen base model is still stored in 16-bit. For a 65B model that is about 130 GB just to hold the weights, so it still cannot fit on one GPU. After LoRA, the base weights are the dominant memory cost.

**QLoRA's idea:** the base weights are frozen and never updated, so they do not need high precision. Store them in 4-bit and keep only the small trainable adapters in 16-bit. The QLoRA paper fine-tunes a 65B model on a single 48 GB GPU this way, with quality matching 16-bit fine-tuning on the benchmarks they tested.

Rough numbers for a 7B model:

- Full fine-tune with Adam: ~110 GB
- LoRA: ~14 GB for weights plus adapters and activations
- QLoRA: ~4 GB for weights plus adapters and activations

## 2. The three techniques inside QLoRA

Naive 4-bit quantization would hurt quality, so QLoRA adds three things.

### 2.1 Block-wise quantization with NF4 (4-bit NormalFloat)

**Basic quantization:** map each float to the nearest of 16 allowed values (4 bits = 16 levels) and store the index.

**Block-wise:** split the weights into blocks of 64. Each block gets its own scale:

```
c      = absmax(block)               # scale constant, one per block
X_norm = X / c                       # now in [-1, 1]
q      = argmin_i | X_norm − Q_i |   # nearest of the 16 levels
```

Dequantizing gives `X ≈ c · Q_q`. Blocks matter because one outlier would otherwise stretch the range for the whole tensor and crush the resolution of every normal weight. With blocks, an outlier only damages its own 64 neighbours.

**Why NF4 instead of plain int4?** Plain int4 spaces its 16 levels evenly. But pretrained weights are roughly Gaussian: most values sit near zero and few in the tails. Uniform levels waste resolution on the sparse tails and under-serve the dense center.

NF4 places the 16 levels at quantiles of a N(0,1) distribution, so each level is used by an equal share of weights. This is information-theoretically optimal for normally distributed data. Practical details:

- The levels are normalized to [−1, 1] to match the absmax scaling.
- The set is made asymmetric (8 positive and 7 negative levels, plus an exact 0) so that zero, which is very common in weights and padding, is represented exactly.

### 2.2 Double quantization

Each block of 64 weights needs one fp32 constant `c`, which costs 32/64 = **0.5 bits per parameter**. That is a large overhead on top of 4 bits.

Fix: quantize the constants too. Quantize the `c` values to 8-bit, in blocks of 256, with a second-level fp32 constant:

```
overhead = 8/64 + 32/(64·256) ≈ 0.127 bits/param
saving   ≈ 0.373 bits/param  (~3 GB for a 65B model)
```

### 2.3 Paged optimizers

Long sequences with gradient checkpointing cause occasional memory spikes that trigger out-of-memory crashes. QLoRA uses NVIDIA unified memory to automatically page optimizer states to CPU RAM during a spike and bring them back when needed. This is a stability fix, not a quality fix.

## 3. The mathematical formula

The forward pass of one QLoRA linear layer:

```
Y = X · doubleDequant(c₁, c₂, W^NF4)  +  X · L₁ · L₂
      └──── frozen base, 4-bit stored ────┘   └─ trainable LoRA, bf16 ─┘

doubleDequant(c₁, c₂, W^NF4) = dequant( dequant(c₁, c₂), W^NF4 ) = W^BF16
```

L₁ and L₂ are LoRA's B and A, with the α/r scaling folded in.

Key points:

- **Storage is 4-bit, compute is bf16.** Weights are dequantized to bf16 on the fly, used in the matmul, then discarded. No matmul runs in 4-bit.
- **Gradients flow through the dequantized weights to the adapters.** W^NF4 itself gets no gradient and is never updated. The backward pass needs the dequantized W to compute ∂L/∂X, so it dequantizes again.
- Only L₁ and L₂ and their optimizer states exist in high precision.

## 4. Defects and limitations

1. **Quantization error is permanent.** What the model actually uses is `W + E`, where E is the quantization error. The adapter can compensate for E on the fine-tuning task, but it was never trained to undo it everywhere. Because B is initialized to 0, the model at step 0 is the degraded quantized model, not the original. Fixes include **LoftQ** and **LQ-LoRA**, which initialize A and B by SVD so that `Q + BA ≈ W` (minimizing ‖W − Q − BA‖_F).
2. **Slower than LoRA in 16-bit.** Every forward and backward pass pays the dequantization cost. Time is traded for memory.
3. **Merging is awkward.** After training you would like to fold BA into W for fast inference, but W is 4-bit. Merging into a 16-bit copy gives weights that differ slightly from what the adapters were trained against, and re-quantizing the merged result adds more error. **QA-LoRA** targets this problem.
4. **No compute speedup.** Activations and arithmetic stay in bf16, so memory is saved, not FLOPs.
5. **Inherits LoRA's limits.** Low-rank capacity can be insufficient for tasks that need big behavioral shifts or new knowledge.
6. **NF4's assumption is imperfect.** Real weights have heavy tails and outlier channels in some layers, so "approximately Gaussian" is not uniformly true.

## 5. Conditions: when it fits and when it does not

Use QLoRA when:

- GPU memory is the binding constraint (the model does not fit in 16-bit, or you want larger batches or longer context).
- You can accept slower training in exchange.
- The task is adaptation (style, instruction following, domain tuning) rather than teaching entirely new capabilities.

Prefer plain LoRA when the model fits comfortably in 16-bit and you care about training speed or exact merge fidelity. Prefer full fine-tuning when you have the hardware and need maximum capacity.

## 6. Coding plan

Conceptual understanding matters most for interviews, but a small amount of code makes the ideas stick.

1. **From scratch (next step):** implement block-wise absmax quantization and NF4 level construction in about 30 lines of PyTorch. Compare reconstruction error of uniform int4 vs NF4 on a Gaussian tensor, and measure double quantization's memory saving.
2. **Practical:** run QLoRA with `bitsandbytes` + `peft` on a small model:

```python
BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)
```

Then compare memory against plain LoRA.

## 7. Quick recap

- **Need:** after LoRA, frozen 16-bit base weights dominate memory.
- **Solution:** store the base in 4-bit, compute in bf16, train only bf16 adapters.
- **Enablers:** NF4 (quantile-based levels for Gaussian weights), block-wise scaling (outlier containment), double quantization (shrinks scale-constant overhead), paged optimizers (avoid OOM spikes).
- **Defects:** irreducible quantization error, slower training, messy merging, no FLOP savings, LoRA's capacity limits.
- **Follow-ups to know:** LoftQ, LQ-LoRA, QA-LoRA.
