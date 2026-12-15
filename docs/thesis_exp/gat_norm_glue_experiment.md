# GAT-GLUE with normalized edge weights in the attention prior

**Branch:** `GAT_NORM_GLUE` (built on `GAT_GLUE`; commit `5ac0b07`, 31 July 2026)
**Status:** implementation and a unit test only. No evaluation results were located for this variant.
**Author:** Pegah Aryadoost (MSc thesis, Simon Fraser University).

This document explains what this branch changes, why, and what it implies. It was written in December 2026 from the branch contents. It includes one new check, done while writing: **under GLUE's default edge normalization, this variant is mathematically identical to `GAT_GLUE`** (Section 4).

---

## 1. Summary

- **Idea.** `GAT_GLUE` biases each attention score with the log of the **raw** prior edge weight. This branch uses the log of GLUE's **normalized** edge weight instead, the same weights the original GCN encoder uses.
- **Change.** In `GATGraphEncoder.forward`, the attention layer receives `enorm` in place of `ewt` (`scglue/models/sc.py`), plus wording updates in `nn.py`. A unit test (`tests/test_gat_normalized_weights.py`) checks that the encoder uses the supplied normalized weights.
- **Finding.** GLUE's default normalization (`normalize_edges(..., method="keepvar")`) divides every edge entering a vertex by the **same** factor, √(in-degree of that vertex). The attention softmax is taken over exactly those edges, so the factor cancels. The attention coefficients, and therefore the whole model, are identical to `GAT_GLUE` up to floating-point rounding (checked numerically: maximum difference 1.1 × 10⁻¹⁶).
- **Consequence.** Training this branch would reproduce `GAT_GLUE`'s results. To test a genuinely different prior, the normalization would have to depend on the **source** vertex as well (for example GLUE's `"sym"` option), or the weights would have to enter the messages, not only the softmax.

---

## 2. Motivation

In `GAT_GLUE` the attention logit for edge j → i is

logit_ji = e_ji + log w_ji

where `e_ji` is the learned score and `w_ji` the raw prior weight. GLUE's original GCN encoder instead uses normalized weights `p̃_ji = w_ji / √d_i`, which keep a vertex's representation from growing with its number of neighbours. The idea was to give attention the same normalized prior as the GCN, to make the two encoders more comparable and to reduce any bias towards high-degree vertices.

---

## 3. The change

| | `GAT_GLUE` | `GAT_NORM_GLUE` |
|---|---|---|
| Weight passed to attention | raw `ewt` | normalized `enorm` |
| Attention logit | e_ji + log w_ji | e_ji + log(w_ji / √d_i) |
| Everything else | identical | identical |

The test builds a three-vertex encoder with the attention head set to zero, so only the supplied weights determine the coefficients. It checks that changing the raw weights (0.5 / 0.5 vs 100 / 1) leaves the output unchanged, and that the output follows the supplied `enorm` (0.8 / 0.2 gives 1.4; reversed, 2.6).

---

## 4. Why the change has no effect

**Step 1. What GLUE's normalization does.** In `scglue/num.py`, `normalize_edges` with the default `method="keepvar"` computes, for an edge j → i,

enorm_ji = w_ji / √d_i,  where d_i = Σ_k w_ki (weighted in-degree of the **target** i)

It never uses the source vertex's degree. All callers in this branch (`glue.py`, `scglue.py`) use the default.

**Step 2. What the softmax does.** For a fixed target `i`, the attention coefficients are

α_ji = exp(e_ji + log enorm_ji) / Σ_k exp(e_ki + log enorm_ki)

**Step 3. The factor cancels.** log enorm_ji = log w_ji − ½ log d_i. The term −½ log d_i is the same for every edge entering `i`, so it multiplies numerator and denominator by the same number exp(−½ log d_i):

α_ji (normalized) = α_ji (raw)

**Small example.** Vertex `i` has a self-loop and two neighbours, all weight 1, so d_i = 3 and every enorm = 1/√3 ≈ 0.577. With learned scores e = (0.2, 0.0, −0.4):
- raw: softmax(0.2, 0.0, −0.4) = (0.42, 0.35, 0.23)
- normalized: softmax(0.2 − 0.549, 0.0 − 0.549, −0.4 − 0.549) = (0.42, 0.35, 0.23), the same (log 0.577 = −0.549)

**Numerical check.** On a random graph with 30 vertices, 150 edges, random positive weights and random scores, the largest difference between the two sets of coefficients was 1.1 × 10⁻¹⁶.

**Why the unit test still passes.** It supplies hand-chosen `enorm` values (0.8 / 0.2) for two edges entering the same vertex. From the test's raw weights (0.5 / 0.5), `keepvar` would give two equal values, not 0.8 / 0.2: it scales both edges entering a vertex by the same factor, so their ratio always equals the raw ratio. It confirms the plumbing (the encoder uses whatever `enorm` it is given), not that the variant behaves differently on real graphs.

---

## 5. Results

No numerical results were located for this variant. The thesis research record (13 Dec 2026) states: *"A GAT_NORM worktree was historically discussed, but a distinct certified numerical result set was not located."* Section 4 shows that, with default settings, its results would equal `GAT_GLUE`'s apart from run-to-run randomness.

---

## 6. What this means for the thesis

- **Do not report GAT_NORM as a separate architecture.** Under default settings it is GAT-GLUE.
- **If a normalized prior is wanted,** it must break the per-target symmetry, for example:
  - symmetric normalization (`method="sym"`, which also divides by √(out-degree of the source)), so high-degree peaks get a smaller prior
  - using the weights in the messages (`p_i = Σ_j s_ji · α_ji · enorm_ji · h_j`), not only in the softmax
- **More generally,** any per-target rescaling of attention logits is invisible to a softmax over that target's edges. This is a useful check for any future attention variant.

---

## 7. Limitations

- The equivalence assumes GLUE's default `keepvar` normalization, which is what this branch uses. It would not hold if `normalize_edges` were called with `"out"` or `"sym"`.
- "Identical" is up to floating-point rounding; training runs can still differ through nondeterministic GPU operations, as any two runs of the same model can.

---

## 8. Reproducibility

### 8.1 Files on this branch

| What | Where |
|---|---|
| Encoder change | `scglue/models/sc.py` (`GATGraphEncoder.forward` passes `ewt=enorm`) |
| Attention layer (wording only) | `scglue/models/nn.py` |
| Unit test | `tests/test_gat_normalized_weights.py` |
| Normalization rule | `scglue/num.py` (`normalize_edges`, default `"keepvar"`) |

### 8.2 Run the test

```bash
pytest tests/test_gat_normalized_weights.py
```

### 8.3 Check the equivalence yourself

```python
import numpy as np
rng = np.random.default_rng(0)
n, E = 30, 120
s = np.r_[rng.integers(0, n, E), np.arange(n)]      # sources (+ self-loops)
t = np.r_[rng.integers(0, n, E), np.arange(n)]      # targets (+ self-loops)
w = rng.uniform(0.02, 1, len(s))                    # raw weights
indeg = np.bincount(t, weights=w, minlength=n)
enorm = w / np.sqrt(indeg[t])                       # GLUE "keepvar"
e = rng.normal(size=len(s))                         # learned scores
def att(logw):
    z, a = e + logw, np.empty(len(s))
    for i in range(n):
        m = t == i
        a[m] = np.exp(z[m] - z[m].max()) / np.exp(z[m] - z[m].max()).sum()
    return a
print(np.abs(att(np.log(w)) - att(np.log(enorm))).max())   # ~1e-16
```
