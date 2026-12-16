# DoRA and AdaLoRA: Logic, Math and Simulation

Study notes, continuing from the QLoRA notes. DoRA changes what the adapter learns (how the update is parameterized). AdaLoRA changes where the rank budget goes (how capacity is allocated across matrices).

## Part 1: DoRA (Weight-Decomposed LoRA)

### 1.1 The defect in LoRA

LoRA learns ΔW = BA and adds it to W₀. Full fine-tuning tends to reach slightly higher quality than LoRA, especially at low rank. The DoRA authors looked at how weights change. Any weight matrix splits into magnitude (how long each column is) and direction (which way it points):

```
W = m · V / ‖V‖_c        m = column norms of W (a vector),  V/‖V‖_c = unit-length columns
```

As I understand their analysis: under full fine-tuning, direction and magnitude can change fairly independently, while under LoRA they move together in proportion. Their reading is that LoRA's single additive update ties the two together, which limits how closely it can imitate full fine-tuning. This is the paper's empirical analysis and hypothesis, not a proven law.

### 1.2 Tiny example of the coupling

One column of W₀ is w = \[3, 4\], so magnitude m = 5 and direction \[0.6, 0.8\].

- A LoRA-style update adds \[1, 0\], giving \[4, 4\]. The direction rotated to \[0.707, 0.707\] and the magnitude grew to 5.657. Both changed in one step.
- To rotate the direction while keeping length 5, a plain additive update makes that awkward, because every addition also changes the length.

### 1.3 What DoRA does

```
W' = m · (W₀ + BA) / ‖W₀ + BA‖_c
```

- m is a trainable magnitude vector, one number per column, initialized to ‖W₀‖\_c.
- W₀ + BA supplies the direction. Dividing by its column norm throws away its length.
- So BA only says which way, and m separately says how long.

Simulation check (same column): with m kept at 5, DoRA gives \[3.536, 3.536\] (norm 5.0, direction rotated). With m changed to 6 and the same direction, it gives \[4.243, 4.243\] (norm 6.0). The two are independent knobs.

### 1.4 Cost and trade-offs

- Extra parameters: just m, one vector per matrix. Tiny compared with the adapter.
- No inference overhead: after training, compute W' once and merge it into a normal weight matrix.
- Training overhead is real. The column norm of W₀ + BA needs the full d×k matrix materialized in every layer at every step, which costs memory and time compared with LoRA. The paper reduces this by treating the norm as a constant (detaching it from the gradient graph), and reports a sizeable memory saving with little accuracy loss. Check the exact figures in the paper before quoting them.
- Gains are strongest at low rank, per the authors. It combines with quantization (QDoRA).
- The improvement is real but often modest, not a different order of capability.

## Part 2: AdaLoRA (adaptive rank allocation)

### 2.1 The defect in LoRA

LoRA uses the same rank r for every matrix. But matrices are not equally important: some layers, and FFN versus attention matrices, benefit from more capacity than others. A uniform r wastes rank on unimportant matrices and starves important ones.

### 2.2 Background math: SVD, eigenvectors, Eckart–Young

**Rank-1 pieces.** A rank-1 matrix is an outer product u vᵀ. For u = \[1, 2\]ᵀ and vᵀ = \[3, 1, 2\]:

```
u vᵀ = [3 1 2]
       [6 2 4]        row 2 is 2 × row 1: one independent pattern
```

Applied to an input x it works as a one-lane channel: read (compress x into one number x·u), then write (spread it along the fixed pattern vᵀ). A matrix of rank r is a sum of r such channels. For LoRA, BA = Σᵢ (column i of B)(row i of A), so rank r means r channels.

**SVD.** Any matrix factors as

```
ΔW = U Σ Vᵀ = Σᵢ σᵢ · uᵢ vᵢᵀ       σ₁ ≥ σ₂ ≥ ... ≥ 0,  uᵢ, vᵢ orthonormal
```

**Eigenvector link.** Multiplying out gives ΔWᵀΔW = V Σ² Vᵀ and ΔWΔWᵀ = U Σ² Uᵀ. So the right singular vectors are eigenvectors of ΔWᵀΔW, the left singular vectors are eigenvectors of ΔWΔWᵀ, and singular values are the square roots of the eigenvalues.

**Positive semi-definite (PSD).** For any ΔW, xᵀ(ΔWᵀΔW)x = ‖ΔWx‖² ≥ 0, so ΔWᵀΔW and ΔWΔWᵀ are PSD: symmetric with non-negative eigenvalues. That is why singular values are real and non-negative. Check with ΔW = diag(3, 1): ΔWᵀΔW = diag(9, 1), eigenvalues 9 and 1, singular values 3 and 1. AdaLoRA uses this structure (SVD form, orthonormality) but does not impose PSD on ΔW itself, and its λ's can be negative.

**Spectral theorem.** Every real symmetric matrix can be written M = V D Vᵀ with V orthogonal and D real diagonal. Applied to the PSD matrix ΔWᵀΔW it gives orthonormal eigenvectors vᵢ with eigenvalues σᵢ². Defining uᵢ = ΔW vᵢ / σᵢ gives orthonormal uᵢ and the SVD. So the chain is: spectral theorem, then the SVD exists for every matrix, then AdaLoRA's form PΛQ can represent any ΔW of rank at most r.

**Eckart–Young–Mirsky theorem.** The best rank-r approximation of a matrix (in Frobenius norm) keeps the top r terms, with error exactly √(σᵣ₊₁² + σᵣ₊₂² + ...). Example: ΔW = diag(5, 0.1). Dropping the second term costs exactly 0.1. Dropping the first would cost 5. So removing the smallest singular value is the least damaging removal. This is also the theorem LoftQ used for its rank-r SVD of the residual.

### 2.3 Why plain LoRA cannot use this

LoRA's BA has no canonical scale. For any invertible S, BA = (BS)(S⁻¹A). Example: B = \[2, 0\]ᵀ, A = \[1, 3\] and B' = \[1, 0\]ᵀ, A' = \[2, 6\] give the same product, but column norms differ. So the size of a column of B or row of A says nothing about how much that channel matters, and there is nothing clean to prune.

### 2.4 AdaLoRA's parameterization

```
ΔW = P Λ Q       P ∈ R^{d×r},  Λ = diag(λ₁..λ_r),  Q ∈ R^{r×k}
```

It mimics the SVD. A triplet (λᵢ, pᵢ, qᵢ) is one rank-1 channel: pᵢ is the read direction, qᵢ the write pattern, λᵢ its strength. The dedicated λ gives every channel its own strength knob, which plain LoRA lacks.

Initialization, as I understand the paper: P and Q random Gaussian, Λ = 0, so ΔW = 0 at the start, like LoRA's B = 0.

### 2.5 Why zeroing λ lowers the rank

**Column-row expansion.** A product is a sum of outer products, one per inner index:

```
P Λ Q = Σᵢ λᵢ · (column i of P)(row i of Q)
```

The terms are added independently, so deleting one leaves the others untouched. Example with P = Q = I, Λ = diag(3, 1) and x = \[2, 5\]: x·ΔW = \[6, 5\] = \[6, 0\] (channel 1) + \[0, 5\] (channel 2). Set λ₂ = 0 and x·ΔW = \[6, 0\]. Channel 1's contribution is exactly unchanged.

**Rank statement.** rank(PΛQ) ≤ number of nonzero λ. If P has orthonormal columns and Q has orthonormal rows, then Pᵀ ΔW Qᵀ = (PᵀP) Λ (QQᵀ) = Λ, which gives rank(ΔW) = rank(Λ) = number of nonzero λ.

**Why orthonormality matters.** Without it, channels can overlap. Counterexample: p₁ = p₂ = e₁, q₁ = e₁, q₂ = e₂, λ = (1, 1) gives ΔW = \[\[1, 1\], \[0, 0\]\], which has rank 1 despite two nonzero λ's. With orthonormality, each qᵢ is an eigenvector of ΔWᵀΔW with eigenvalue λᵢ², so |λᵢ| is the singular value and the true size of the channel.

No shapes change during training. P keeps r columns and Q keeps r rows. A zeroed λ turns a channel into a no-op, and the effective rank is the number of nonzero λ's. After training you can slice out the zeroed channels.

### 2.6 The orthogonality penalty

Computing an SVD every step is far too expensive (roughly O(dk·min(d,k)) per matrix). So orthonormality is encouraged by a penalty added to the loss, like weight decay:

```
R(P, Q) = ‖PᵀP − I‖_F² + ‖Q Qᵀ − I‖_F²
total loss = L_task + γ · Σₖ R(Pₖ, Qₖ)
```

```python
loss = task_loss(model(x), y)
for P, Q in adapted_matrices:
    loss += gamma * ((P.T @ P - I).norm()**2 + (Q @ Q.T - I).norm()**2)
loss.backward()
```

What it measures: diagonal entries of PᵀP − I show how far each column's squared length is from 1, and off-diagonal entries show overlap between columns. Example: P = \[\[1\],\[1\]\] gives PᵀP = \[2\], R = 1. Example: P = \[\[1, 1\],\[0, 0\]\] has unit-length columns but identical, so PᵀP − I = \[\[0,1\],\[1,0\]\] and R = 2. That second case is exactly the overlap failure from the counterexample.

The gradient is ∇\_P = 4 P (PᵀP − I), so each optimizer step nudges P and Q toward orthonormal. At the start Λ = 0, so task gradients for P and Q (which are multiplied by λ) are zero, and the penalty is the only thing acting on them. In the Hugging Face peft implementation I recall the weight being called orth\_reg\_weight; verify in the current docs.

Trade-off: γ too small and channels overlap, so "nonzero λ count = rank" and "|λ| = strength" stop being reliable. γ too large and the optimizer fights the task loss. Because it is only a penalty, the rank equality is approximate, and only rank ≤ number of nonzero λ is guaranteed. Exact alternatives (QR re-orthogonalization, Cayley transform, Householder parameterization) cost more or complicate the optimizer.

### 2.7 The importance score

For every parameter w (each λ, each entry of P and Q):

```
I(w) = | w · ∂L/∂w |                       # sensitivity this step
Ī    ← β₁·Ī + (1−β₁)·I                      # smoothed sensitivity
U    ← β₂·U + (1−β₂)·| I − Ī |              # uncertainty (local temporal variation)
s(w) = Ī · U
```

Why w · gradient: setting w to 0 changes the loss by about −w·∂L/∂w (first-order Taylor), so |w · grad| estimates how much the loss depends on w. Example: λ = 0.5 with gradient 0.2 gives I = 0.1, while λ = 0.01 with gradient 3 gives I = 0.03.

**Worked example of the running statistics** (β = 0.5 for easy arithmetic, λ = 0.5):

|  | gradient | I | Ī | U | s = Ī·U |
| --- | --- | --- | --- | --- | --- |
| Step 1 | 0.2 | 0.1 | 0.05 | 0.025 | 0.00125 |
| Step 2 | 0.6 | 0.3 | 0.175 | 0.075 | 0.0131 |

**Combine into a channel score.** A triplet has a scalar λ and two vectors. The vector parts are averaged, not summed, so they do not drown out λ and so matrix size does not matter:

```
S_i = s(λᵢ) + mean_j s(P_ji) + mean_j s(Q_ij)
```

Example: s(λ) = 0.8, s over p = \[0.2, 0.4\], s over q = \[0.1, 0.3\] gives S = 0.8 + 0.3 + 0.2 = 1.3.

### 2.8 Why Ī·U: what PLATON says

The score is inherited from an earlier pruning method, PLATON (Zhang et al., ICML 2022, https://arxiv.org/abs/2206.12562). That AdaLoRA uses the same formula is from my recollection; I verified only the PLATON side.

PLATON's reasoning, paraphrased from the paper:

- Importance scores are computed on small mini-batches and can vary by orders of magnitude during training.
- Because of this, weights can keep flipping between pruned and active, which destabilizes or derails training.
- Uncertainty is measured as the gap between the current importance and its moving average. A large gap means the current score is an unreliable indicator, so the weight should be kept even if its score is small.
- They frame this as an upper confidence bound: for weights with low importance but high uncertainty, the method tends to retain them.
- The actual metric is the product of the smoothed importance and the temporal variation, not the sum. They report that this metric varies much less over training than plain sensitivity.

A general upper confidence bound is estimate plus uncertainty, an optimistic guess. The paper's formula multiplies instead.

**Simulation 1: what the product does.** Toy noise model: per-step sensitivity I = |N(μ, σ)|, 300 steps, β = 0.85.

| Parameter | mean I | Ī | U | Ī·U |
| --- | --- | --- | --- | --- |
| A steady, important (μ=1, σ=0.05) | 0.998 | 0.992 | 0.036 | 0.0359 |
| B noisy, important (μ=1, σ=1) | 1.150 | 0.753 | 0.390 | 0.2937 |
| C steady, unimportant (μ=0.05, σ=0.01) | 0.050 | 0.049 | 0.006 | 0.0003 |
| D noisy, unimportant (μ=0.05, σ=0.5) | 0.395 | 0.400 | 0.168 | 0.0672 |

- Ranking by Ī alone: A, B, D, C.
- Ranking by Ī·U: B, D, A, C.

The product rewards the noisy parameters. B (noisy, important) ranks first, which matches the paper's intent of not pruning a weight whose estimate is unreliable. But A, the steady and clearly important parameter (mean importance about 2.5 times D's), ranks below D, a noisy mostly-unimportant one. Stability is being penalized.

Caveats: this is my own toy noise model, not real training, and real implementations may differ in details. I could not find in the paper's excerpts how the steady-important case is reconciled, so treat it as an open question rather than a proven flaw. In real training, gradients are noisy enough that U is rarely near zero, which probably limits how often this bites.

### 2.9 The budget schedule

The budget b(t) is the total number of nonzero triplets across all matrices. It starts above the target and decays on a cubic curve:

```
b(t) = b(0)                                                          for t < t_i          (warm-up)
b(t) = b(T) + (b(0) − b(T)) · (1 − (t − t_i)/(T − t_i − t_f))³      for t_i ≤ t < T − t_f  (pruning)
b(t) = b(T)                                                          for t ≥ T − t_f      (final)
```

This is my corrected form (an earlier version I wrote had t\_f in the numerator, which misbehaves). I have not checked it against the paper's printed equation, so verify there before quoting it.

With T = 1000, t\_i = 200, t\_f = 200 and budget 16 to 8, the schedule is fast at first and slows near the end. Pruning happens every ΔT steps, not every step.

### 2.10 The full training loop

Settings you choose beforehand: target budget, initial budget (I recall about 1.5 times the target), warm-up length t\_i, final-phase length t\_f, pruning interval ΔT, smoothing β₁ and β₂, and penalty weight γ. In peft I recall these as init\_r, target\_r, tinit, tfinal, deltaT, beta1, beta2, orth\_reg\_weight; check current docs.

Every step:

1. Forward: y = x·W₀ + x·PΛQ.
2. Loss: task loss plus γ times the orthogonality penalty over all adapted matrices.
3. Backward: gradients for every λ, P and Q.
4. Update I, Ī, U, s for every parameter, then combine into S for every channel.
5. Optimizer step: update all of λ, P, Q (ordinary training, unrelated to the scores).
6. Only every ΔT steps in the pruning phase: pool all channels from all matrices into one ranking by S, keep the top b(t), and set the λ of every other channel to 0 (a mask, not a deletion).

Two jobs run together: learning (every step, driven by the task loss) and budget cutting (every ΔT steps, driven by importance scores that also come from the task loss). The surviving channels keep training and partly compensate for what was removed. A masked channel has λ = 0 but its gradient for λ is generally not zero, so as I understand it a channel could re-enter later if its score rises. Check the paper on this. At the end, optionally drop the zeroed channels and merge W = W₀ + PΛQ, so inference costs nothing extra.

You set how much capacity to give and how fast to squeeze it. The model decides where the capacity ends up.

### 2.11 How per-matrix ranks come out of one global list

There is no step where a matrix is assigned a rank. A matrix's rank is the number of its channels that survive one global cut. Example with budget 4:

| Channel | Matrix | Score |
| --- | --- | --- |
| A1 | attention | 0.90 |
| A2 | attention | 0.05 |
| A3 | attention | 0.02 |
| F1 | FFN | 0.80 |
| F2 | FFN | 0.60 |
| F3 | FFN | 0.30 |

Sorted: A1 0.90, F1 0.80, F2 0.60, F3 0.30 | A2 0.05, A3 0.02. Keep the top 4, so attention keeps rank 1 and FFN keeps rank 3. The same scores with budget 2 give 1 and 1, and with budget 5 give 2 and 3. The ranking must be global: taking the top 2 from each matrix separately would give plain uniform LoRA.

**Simulation 2: global pruning over the schedule.** Four matrices with four channels each (16 total), fixed illustrative scores, budget falling from 16 to 8:

| Step | Budget | attn\_q | attn\_v | ffn\_up | ffn\_dn |
| --- | --- | --- | --- | --- | --- |
| 100 | 16 | 4 | 4 | 4 | 4 |
| 200 | 16 | 4 | 4 | 4 | 4 |
| 300 | 13 | 2 | 4 | 4 | 3 |
| 400 | 10 | 1 | 3 | 4 | 2 |
| 500 | 9 | 0 | 3 | 4 | 2 |
| 600 | 8 | 0 | 3 | 3 | 2 |
| 800 | 8 | 0 | 3 | 3 | 2 |

The split of 0, 3, 3, 2 comes entirely from the scores. In this toy, attn\_q lost all its channels. Whether the real implementation allows a matrix to reach rank 0 I have not checked. The scores here are fixed by hand, so real runs differ because scores evolve during training.

### 2.12 Limits of AdaLoRA

- Orthogonality is only soft, so rank and strength readings are approximate.
- The importance score is a first-order estimate that ignores interactions between pruned channels.
- Gradient-based scores are noisy, and the product with uncertainty has the oddity shown in Simulation 1.
- Many hyperparameters: initial and target budgets, schedule, β₁, β₂, γ.
- Extra training cost from the penalty and importance tracking.
- Gains over a well-tuned uniform-rank LoRA applied to all linear layers are context-dependent.

## Part 3: Comparison and interview lines

| Method | Fixes | Idea |
| --- | --- | --- |
| LoRA | Memory/params of full fine-tuning | Low-rank additive update, same rank everywhere |
| QLoRA | Base-weight memory | Same, with a 4-bit base |
| DoRA | LoRA's coupling of magnitude and direction (the what) | Learn a magnitude vector separately from a LoRA-updated direction |
| AdaLoRA | Uniform rank allocation (the where) | SVD-shaped update, importance scores, prune channels globally to a budget |

- DoRA: "splits the weight into magnitude and direction so they can be learned independently; merges back with no inference overhead."
- AdaLoRA: "parameterizes the update as PΛQ with soft orthogonality, scores each rank-1 channel by smoothed sensitivity times uncertainty, and prunes globally along a cubic budget schedule, so ranks differ per matrix."

## Appendix: simulation code

```python
import numpy as np
rng = np.random.default_rng(0)

# 1. importance score: smoothed sensitivity x uncertainty
def run_scores(mu, sigma, steps=300, b1=0.85, b2=0.85):
    I_bar, U, I_hist = 0.0, 0.0, []
    for _ in range(steps):
        I = abs(rng.normal(mu, sigma))
        I_bar = b1 * I_bar + (1 - b1) * I
        U = b2 * U + (1 - b2) * abs(I - I_bar)
        I_hist.append(I)
    return np.mean(I_hist), I_bar, U, I_bar * U

# 2. cubic budget schedule and global pruning
def budget(t, b0=16, bT=8, T=1000, ti=200, tf=200):
    if t < ti: return b0
    if t >= T - tf: return bT
    return bT + (b0 - bT) * (1 - (t - ti) / (T - ti - tf)) ** 3

scores = {"attn_q": [0.30, 0.10, 0.04, 0.02], "attn_v": [0.95, 0.70, 0.40, 0.08],
          "ffn_up": [0.90, 0.85, 0.60, 0.35], "ffn_dn": [0.75, 0.50, 0.12, 0.05]}
flat = [(s, m, i) for m, lst in scores.items() for i, s in enumerate(lst)]
for t in [100, 200, 300, 400, 500, 600, 800]:
    b = int(round(budget(t)))
    keep = sorted(flat, key=lambda x: -x[0])[:b]
    print(t, b, {m: sum(1 for _, mm, _ in keep if mm == m) for m in scores})

# 3. DoRA toy: magnitude vs direction
w = np.array([3.0, 4.0]); lora = w + np.array([1.0, 0.0])
m = np.linalg.norm(w)
print(m * lora / np.linalg.norm(lora))        # direction changes, norm stays 5
print(6.0 * lora / np.linalg.norm(lora))      # same direction, norm 6
```

## 
