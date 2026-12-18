# KronA: Kronecker Adapter, Explained

A study note on the Kronecker product and why it is used for parameter-efficient fine-tuning (PEFT).

## 1. The Kronecker product

For A of size a1 × a2 and B of size b1 × b2, the Kronecker product A ⊗ B is a matrix of size (a1·b1) × (a2·b2). Each entry of A scales a full copy of B, so block (i, j) of the result equals A\[i, j\] · B.

### Worked example

Take A = \[\[1, 2\], \[3, 4\]\] and B = \[\[0, 5\], \[6, 7\]\].

A ⊗ B is the 4 × 4 matrix:

|  |  |  |  |
| --- | --- | --- | --- |
| 0 | 5 | 0 | 10 |
| 6 | 7 | 12 | 14 |
| 0 | 15 | 0 | 20 |
| 18 | 21 | 24 | 28 |

Two 2 × 2 matrices (8 numbers) produce a 4 × 4 matrix (16 entries). Every entry is a product of one number from A and one from B, so the 16 entries are not independent. A is the coarse pattern (how strongly each block appears) and B is the tile stamped into every block. The top-right block is exactly 2 · B.

### Key property: rank multiplies

rank(A ⊗ B) = rank(A) · rank(B).

In the example, det(A) = −2 and det(B) = −30, so both have rank 2, and A ⊗ B has rank 4 (full rank).

## 2. Why it was introduced

Fine-tuning a layer with frozen weights W means learning an update ΔW. Training all of ΔW is too expensive, so PEFT methods compress it.

**LoRA** writes ΔW = B·A with a small inner dimension r. This has a hard limitation:

- **Rank bottleneck.** rank(ΔW) ≤ r no matter how long you train. If the task needs a higher-rank update, LoRA cannot express it.

**KronA** compresses ΔW differently:

ΔW = A ⊗ B, with a1·b1 = d\_out and a2·b2 = d\_in.

Only A and B are trained and W stays frozen.

## 3. The defect it fixes

KronA keeps the parameter count tiny but removes the low-rank cap. For a 4096 × 4096 layer:

| Method | Trainable params | Max rank of ΔW |
| --- | --- | --- |
| LoRA, r = 8 | \~65K | 8 |
| KronA, A and B both 64 × 64 | \~8K | up to 4096 |

LoRA buys a few directions of freedom. Kronecker buys a structured update that can touch every direction of the layer.

## 4. Why it stays cheap to compute

You never build the full ΔW. With column-major vec, the identity is:

(A ⊗ B) vec(X) = vec(B X Aᵀ)

where X is b2 × a2. Instead of multiplying by a huge matrix, you reshape the input into X and multiply by the two small matrices.

### Check on the 2 × 2 example

Let X = I (the 2 × 2 identity), so vec(X) = \[1, 0, 0, 1\].

- Left side: (A ⊗ B) · \[1, 0, 0, 1\] is column 1 plus column 4 of A ⊗ B, which is \[0, 6, 0, 18\] + \[10, 14, 20, 28\] = \[10, 20, 20, 46\].
- Right side: B · I · Aᵀ = B · Aᵀ = \[\[10, 20\], \[20, 46\]\], and its column-major vec is \[10, 20, 20, 46\].

Both sides match.

### Merging

As with LoRA, ΔW can be merged into W after training, so there is no extra inference latency in the merged form.

## 5. Trade-offs

- **Rigid structure.** A low-rank update can be any matrix of rank ≤ r. A Kronecker update must have the block-repeating form. Whether that matches what a layer needs is an empirical question.
- **Extra hyperparameter.** The factor shapes (a1, a2, b1, b2) must be chosen, and different choices change both parameter count and what the update can represent.
- **Initialization.** ΔW should start at zero so training begins from the pretrained model. With a product of two factors, that means initializing one factor to zero.

## 6. Summary

- The Kronecker product builds a big matrix from two small ones, with every entry being a product of one entry from each.
- Its rank is the product of the factor ranks, so small factors can give a high-rank update.
- KronA uses this to avoid LoRA’s rank cap at a lower parameter count.
- The reshape identity keeps compute cheap without ever forming the full matrix.
- The cost is a rigid structure and a factor-shape hyperparameter.

## 7. Next steps

- Derive the vec identity in general, using the 2 × 2 case as a guide.
- Then implement KronA as a layer and compare against LoRA at matched parameter budgets.
