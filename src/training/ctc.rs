//! CTC (Connectionist Temporal Classification) loss with gradient.
//!
//! Pure-Rust implementation of the CTC forward-backward algorithm in log
//! space, returning the per-batch loss and the gradient of the loss with
//! respect to the input logits. The caller is responsible for using the
//! gradient to update model parameters via backprop.
//!
//! References:
//! - Graves et al., "Connectionist Temporal Classification" (2006)
//! - Hannun et al., "Sequence Modeling with CTC" (2017), Awni et al.

/// CTC loss + per-timestep gradient for one sample.
///
/// `logits[t, c]` is the network output at time `t` for class `c` (raw logits,
/// NOT log-softmax). `targets` is the target sequence of class indices.
///
/// Returns `(loss, grad_logits)` where:
/// - `loss` is the negative log-likelihood of the target sequence
/// - `grad_logits[t, c]` is d(loss) / d(logits[t, c])
pub fn ctc_loss_and_grad(
    logits: &[f32],
    targets: &[usize],
    num_classes: usize,
    blank: usize,
) -> (f32, Vec<f32>) {
    let t = logits.len() / num_classes;
    debug_assert_eq!(logits.len(), t * num_classes);
    let s = targets.len();

    // Compute log-softmax of logits for stability and reuse.
    let log_probs = log_softmax_2d(logits, t, num_classes);

    // Build extended label: [blank, l1, blank, l2, blank, ..., ls, blank]
    // Length 2*s + 1, with blanks at even indices.
    let mut ext = Vec::with_capacity(2 * s + 1);
    for (i, _) in (0..=s).enumerate() {
        ext.push(blank);
        if i < s {
            ext.push(targets[i]);
        }
    }
    let ext_len = ext.len();

    // Forward variables (log space): alpha[t][s]
    let mut alpha = vec![f32::NEG_INFINITY; t * ext_len];
    // Accumulated log normalization constant (for numerical stability)
    let mut log_norm_accum = 0.0f32;
    // Initialization at t = 0 (row 0, i.e. indices without the t*ext_len offset).
    alpha[0] = log_probs[blank];
    if s > 0 {
        alpha[1] = log_probs[targets[0]];
    }
    // Normalize t=0
    {
        let row = &mut alpha[0..ext_len];
        let norm = log_sum_exp(row);
        if norm > f32::NEG_INFINITY {
            for v in row.iter_mut() {
                if *v > f32::NEG_INFINITY {
                    *v -= norm;
                }
            }
            log_norm_accum += norm;
        }
    }

    // Forward recursion.
    for ti in 1..t {
        for si in 0..ext_len {
            let lp = log_probs[ti * num_classes + ext[si]];
            let mut vals: Vec<f32> = Vec::with_capacity(3);
            // Stay at si
            if alpha[(ti - 1) * ext_len + si] > f32::NEG_INFINITY {
                vals.push(alpha[(ti - 1) * ext_len + si]);
            }
            // Move from si - 1
            if si > 0 && alpha[(ti - 1) * ext_len + (si - 1)] > f32::NEG_INFINITY {
                vals.push(alpha[(ti - 1) * ext_len + (si - 1)]);
            }
            // Move from si - 2 (skip the intervening blank). Valid only when
            // ext[si] is a LABEL different from ext[si-2]: blanks between two
            // distinct labels are optional, but a blank before a repeated
            // label is mandatory. ext alternates blank/label, so ext[si] ==
            // ext[si-2] covers both the blank-destination case (skipping a
            // label — must be forbidden) and repeated labels.
            if si >= 2 && alpha[(ti - 1) * ext_len + (si - 2)] > f32::NEG_INFINITY {
                let allow_skip = ext[si] != blank && ext[si] != ext[si - 2];
                if allow_skip {
                    vals.push(alpha[(ti - 1) * ext_len + (si - 2)]);
                }
            }
            let sum = if vals.is_empty() {
                f32::NEG_INFINITY
            } else {
                log_sum_exp(&vals)
            };
            alpha[ti * ext_len + si] = lp + sum;
        }
        // Normalize this timestep to prevent numerical drift
        let row = &mut alpha[ti * ext_len..(ti + 1) * ext_len];
        let norm = log_sum_exp(row);
        if norm > f32::NEG_INFINITY {
            for v in row.iter_mut() {
                if *v > f32::NEG_INFINITY {
                    *v -= norm;
                }
            }
            log_norm_accum += norm;
        }
    }

    // Loss = -log P(target | input) = -(log_norm_accum + log(alpha[t-1][2s] + alpha[t-1][2s+1]))
    let last_row = &alpha[(t - 1) * ext_len..];
    let last_two = if ext_len >= 2 {
        vec![last_row[ext_len - 1], last_row[ext_len - 2]]
    } else {
        vec![last_row[ext_len - 1]]
    };
    let log_z = log_norm_accum + log_sum_exp(&last_two);
    let loss = -log_z;

    // Backward variables (log space): beta[t][s]
    let mut beta = vec![f32::NEG_INFINITY; t * ext_len];
    // Initialization at t = T-1: end states have beta = 0 (log 1); non-end = -inf.
    beta[(t - 1) * ext_len + (ext_len - 1)] = 0.0;
    if ext_len >= 2 {
        beta[(t - 1) * ext_len + (ext_len - 2)] = 0.0;
    }

    // Backward recursion.
    for ti in (0..t - 1).rev() {
        for si in 0..ext_len {
            let mut vals: Vec<f32> = Vec::with_capacity(3);
            // Stay at si at t+1 (emit L[si] at t+1)
            let lp_stay = log_probs[(ti + 1) * num_classes + ext[si]];
            if beta[(ti + 1) * ext_len + si] > f32::NEG_INFINITY {
                vals.push(beta[(ti + 1) * ext_len + si] + lp_stay);
            }
            // Move from si+1 to si at t+1 (emit L[si+1] at t+1)
            if si + 1 < ext_len && beta[(ti + 1) * ext_len + (si + 1)] > f32::NEG_INFINITY {
                let lp_move = log_probs[(ti + 1) * num_classes + ext[si + 1]];
                vals.push(beta[(ti + 1) * ext_len + (si + 1)] + lp_move);
            }
            // Move from si+2 to si at t+1 (skip): mirror of the forward rule —
            // allowed only when ext[si+2] is a label different from ext[si].
            if si + 2 < ext_len && beta[(ti + 1) * ext_len + (si + 2)] > f32::NEG_INFINITY {
                let allow_skip = ext[si + 2] != blank && ext[si + 2] != ext[si];
                if allow_skip {
                    let lp_skip = log_probs[(ti + 1) * num_classes + ext[si + 2]];
                    vals.push(beta[(ti + 1) * ext_len + (si + 2)] + lp_skip);
                }
            }
            beta[ti * ext_len + si] = if vals.is_empty() {
                f32::NEG_INFINITY
            } else {
                log_sum_exp(&vals)
            };
        }
        // Normalize this timestep to prevent numerical drift
        let row = &mut beta[ti * ext_len..(ti + 1) * ext_len];
        let norm = log_sum_exp(row);
        if norm > f32::NEG_INFINITY {
            for v in row.iter_mut() {
                if *v > f32::NEG_INFINITY {
                    *v -= norm;
                }
            }
        }
    }

    // Posterior gamma[t][c] = sum over s where L[s] == c: alpha[t][s] * beta[t][s] / Z_t
    // where Z_t = sum over all s of alpha[t][s] * beta[t][s] (per-timestep normalization).
    // This ensures gamma sums to 1 at each timestep (gradient sum = 0).
    let mut log_gamma = vec![f32::NEG_INFINITY; t * num_classes];
    for ti in 0..t {
        // Compute per-timestep normalization Z_t = logaddexp over all s of (alpha[t][s] + beta[t][s])
        let mut log_z_t = f32::NEG_INFINITY;
        for si in 0..ext_len {
            let a = alpha[ti * ext_len + si];
            let b = beta[ti * ext_len + si];
            if a > f32::NEG_INFINITY && b > f32::NEG_INFINITY {
                log_z_t = if log_z_t > f32::NEG_INFINITY {
                    logaddexp(log_z_t, a + b)
                } else {
                    a + b
                };
            }
        }
        // Compute gamma[t][c] = sum over s where ext[s]==c of exp(alpha[t][s] + beta[t][s] - log_z_t)
        for si in 0..ext_len {
            let a = alpha[ti * ext_len + si];
            let b = beta[ti * ext_len + si];
            if a > f32::NEG_INFINITY && b > f32::NEG_INFINITY && log_z_t > f32::NEG_INFINITY {
                let c = ext[si];
                let new_val = a + b - log_z_t;
                let cur = log_gamma[ti * num_classes + c];
                log_gamma[ti * num_classes + c] = if cur > f32::NEG_INFINITY {
                    logaddexp(cur, new_val)
                } else {
                    new_val
                };
            }
        }
    }

    // Gradient: d loss / d logits[t][c] = softmax(logits)[t][c] - gamma[t][c]
    // softmax(logits)[t][c] = exp(log_probs[t][c])
    // gamma[t][c] = exp(log_gamma[t][c])
    let mut grad = vec![0.0f32; t * num_classes];
    for ti in 0..t {
        for c in 0..num_classes {
            let softmax_val = log_probs[ti * num_classes + c].exp();
            let gamma_val = if log_gamma[ti * num_classes +c] > f32::NEG_INFINITY {
                log_gamma[ti * num_classes + c].exp()
            } else {
                0.0
            };
            grad[ti * num_classes + c] = softmax_val - gamma_val;
        }
    }

    (loss, grad)
}

/// Batch CTC loss + gradient.
///
/// `logits` is [B, T, C] flattened. `targets` is a list of target sequences.
/// `target_lengths[b]` is the length of each target. All targets use the same
/// blank index. Returns (mean_loss, grad_logits).
pub fn ctc_loss_batch(
    logits: &[f32],
    target_lengths: &[usize],
    targets: &[usize],
    num_classes: usize,
    blank: usize,
) -> (f32, Vec<f32>) {
    let b = target_lengths.len();
    let t = logits.len() / (b * num_classes);
    let mut total_loss = 0.0f32;
    let mut total_grad = vec![0.0f32; logits.len()];

    let mut offset = 0usize;
    for bi in 0..b {
        let l = target_lengths[bi];
        let target = &targets[offset..offset + l];
        offset += l;
        let sample_logits = &logits[bi * t * num_classes..(bi + 1) * t * num_classes];
        let (loss, grad) = ctc_loss_and_grad(sample_logits, target, num_classes, blank);
        total_loss += loss;
        for i in 0..grad.len() {
            total_grad[bi * t * num_classes + i] += grad[i];
        }
    }
    let denom = b as f32;
    total_loss /= denom;
    for g in total_grad.iter_mut() {
        *g /= denom;
    }
    (total_loss, total_grad)
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn log_softmax_2d(logits: &[f32], t: usize, c: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; t * c];
    for ti in 0..t {
        let row = &logits[ti * c..(ti + 1) * c];
        let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for v in row.iter().take(c) {
            sum += (*v - max).exp();
        }
        let log_sum = max + sum.ln();
        for ci in 0..c {
            out[ti * c + ci] = row[ci] - log_sum;
        }
    }
    out
}

fn log_sum_exp(values: &[f32]) -> f32 {
    if values.is_empty() {
        return f32::NEG_INFINITY;
    }
    let max = values.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    if max == f32::NEG_INFINITY {
        return f32::NEG_INFINITY;
    }
    let mut sum = 0.0f32;
    for v in values {
        sum += (v - max).exp();
    }
    max + sum.ln()
}

fn logaddexp(a: f32, b: f32) -> f32 {
    if a == f32::NEG_INFINITY {
        return b;
    }
    if b == f32::NEG_INFINITY {
        return a;
    }
    let (lo, hi) = if a > b { (b, a) } else { (a, b) };
    hi + (-(hi - lo)).exp().ln_1p()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_log_softmax_2d() {
        let logits = vec![1.0, 2.0, 3.0];
        let out = log_softmax_2d(&logits, 1, 3);
        let s: f32 = out.iter().map(|v| v.exp()).sum();
        assert!((s - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_logaddexp() {
        assert!((logaddexp(0.0, 0.0) - std::f32::consts::LN_2).abs() < 1e-4);
        assert!((logaddexp(1.0, 2.0) - 2.313262).abs() < 1e-4);
    }

    #[test]
    fn test_ctc_simple() {
        // Single timestep, single target
        let logits = vec![0.0, 1.0, 0.0]; // 1 timestep, 3 classes
        let targets = vec![1usize];
        let num_classes = 3;
        let blank = 0;
        let (loss, grad) = ctc_loss_and_grad(&logits, &targets, num_classes, blank);
        // For T=1, target=[1]:
        //   alpha[0][0] = y_0(blank), alpha[0][1] = y_0(1) (end state s=1), alpha[0][2] = -inf
        // Z = exp(alpha[0][1]) = y_0(1) (end at s=1)
        // Loss = -log(y_0(1))
        // softmax([0,1,0])[1] = e/(2+e) ≈ 0.422 → loss ≈ 0.86
        assert!(loss > 0.0 && loss < 2.0, "loss should be moderate, got {loss}");
        // grad sum per t = sum(softmax) - sum(gamma) = 1 - 1 = 0
        let sum_grad: f32 = grad.iter().sum();
        assert!(sum_grad.abs() < 1e-3, "grad sum should be ~0, got {sum_grad}");
    }

    #[test]
    fn test_ctc_converges_on_identity() {
        // Construct logits that perfectly predict the target.
        let t = 4usize;
        let _s = 1usize;
        let num_classes = 3usize;
        let blank = 0;
        let targets = vec![1usize];
        // Make logits heavily favor [blank, l1, blank, blank] for the 4 timesteps
        let mut logits = vec![0.0f32; t * num_classes];
        // t=0: blank strongly (indices 0..num_classes)
        logits[0] = 5.0;
        logits[1] = 0.0;
        logits[2] = 0.0;
        // t=1: l1 strongly (indices num_classes..2*num_classes)
        logits[num_classes] = 0.0;
        logits[num_classes + 1] = 5.0;
        logits[num_classes + 2] = 0.0;
        // t=2: blank strongly (indices 2*num_classes..3*num_classes)
        logits[2 * num_classes] = 5.0;
        logits[2 * num_classes + 1] = 0.0;
        logits[2 * num_classes + 2] = 0.0;
        // t=3: blank strongly (indices 3*num_classes..4*num_classes)
        logits[3 * num_classes] = 5.0;
        logits[3 * num_classes + 1] = 0.0;
        logits[3 * num_classes + 2] = 0.0;

        let (loss, grad) = ctc_loss_and_grad(&logits, &targets, num_classes, blank);
        assert!(loss < 0.1, "expected near-zero loss for identity, got {loss}");
        let sum_grad: f32 = grad.iter().sum();
        assert!(sum_grad.abs() < 1e-3, "grad sum should be ~0, got {sum_grad}");
    }

    #[test]
    fn test_ctc_grad_finite_on_random() {
        let t = 8usize;
        let num_classes = 5usize;
        let blank = 0;
        let targets = vec![1, 2, 3];
        let mut logits = vec![0.0f32; t * num_classes];
        for v in logits.iter_mut() {
            *v = (rand::random::<f32>() - 0.5) * 2.0;
        }
        let (loss, grad) = ctc_loss_and_grad(&logits, &targets, num_classes, blank);
        assert!(loss.is_finite(), "loss should be finite, got {loss}");
        assert!(grad.iter().all(|v| v.is_finite()), "grad should be finite");
        // gamma sums to 1 per t (CTC property), so total grad sum = 0
        let sum_grad: f32 = grad.iter().sum();
        assert!(sum_grad.abs() < 1e-2, "grad sum should be ~0, got {sum_grad}");
    }

    #[test]
    fn test_alpha_beta_consistency() {
        let _t = 4usize;
        let num_classes = 3usize;
        let blank = 0;
        let targets = vec![1, 2];
        let logits = vec![1.0, 2.0, 0.5, 0.8, 1.5, 0.3, 1.2, 2.0, 0.5, 0.6, 1.0, 1.8];
        let (loss, _) = ctc_loss_and_grad(&logits, &targets, num_classes, blank);
        assert!(loss > 0.0, "loss should be > 0 for non-perfect prediction, got {loss}");
    }

    /// Regression (2026-12-02): the s-2 skip guard was inverted
    /// (`ext[si] == blank || …` instead of `ext[si] != blank && …`), which made
    /// every label skippable and let all-blank paths "explain" any target —
    /// loss went NEGATIVE and training collapsed to all-blank output.
    /// CTC loss is -log P ≥ 0 always; a negative value is impossible.
    #[test]
    fn test_ctc_loss_never_negative_on_all_blank_confident() {
        // Every frame puts ~all mass on blank; the target can never be emitted.
        // True P(target) = 0 → true loss = +inf; anything ≤ 0 is a lattice bug.
        let t = 63usize;
        let num_classes = 96usize;
        let blank = 95usize;
        let targets = vec![1, 2, 3, 4, 5];
        let mut logits = vec![-10.0f32; t * num_classes];
        for ti in 0..t {
            logits[ti * num_classes + blank] = 10.0;
        }
        let (loss, _) = ctc_loss_and_grad(&logits, &targets, num_classes, blank);
        assert!(
            loss.is_infinite() || loss > 20.0,
            "impossible target must not yield a small/negative loss, got {loss}"
        );
    }

    /// Skip guard: a label between two blanks must actually be emitted.
    /// With only ONE frame favoring `A`, target [A,A] must be far more
    /// expensive than [A] (the second A needs a second A emission; the
    /// buggy rule let the model skip straight across it).
    #[test]
    fn test_ctc_repeated_label_requires_blank_between() {
        let t = 4usize;
        let num_classes = 3usize; // 0 = blank, 1 = A, 2 = B
        let blank = 0usize;
        // frames: blank-favored, A-favored, blank-favored, blank-favored
        let mut logits = vec![-10.0f32; t * num_classes];
        let at = |ti: usize, cls: usize| ti * num_classes + cls;
        logits[at(0, 0)] = 10.0;
        logits[at(1, 1)] = 10.0;
        logits[at(2, 0)] = 10.0;
        logits[at(3, 0)] = 10.0;
        let (loss_a, _) = ctc_loss_and_grad(&logits, &[1], num_classes, blank);
        let (loss_aa, _) = ctc_loss_and_grad(&logits, &[1, 1], num_classes, blank);
        // f32 softmax saturates at a 20-nat gap (p = 1.0 exactly), so loss_a
        // may be exactly 0.0 — the invariant is non-negativity plus ordering.
        assert!(loss_a >= 0.0 && loss_aa > 0.0);
        assert!(
            loss_aa > loss_a + 5.0,
            "emitting two A's must cost much more than one when only one frame favors A: loss(AA)={loss_aa} vs loss(A)={loss_a}"
        );
    }

    /// Fuzz invariant: loss is -log P ≥ 0 whenever finite, over random and
    /// adversarial logit draws (the check that would have caught the
    /// inverted skip guard immediately).
    #[test]
    fn test_ctc_loss_nonnegative_fuzz() {
        let t = 20usize;
        let num_classes = 12usize;
        let blank = 0usize;
        let targets = vec![1usize, 2, 1, 3];
        for seed in 0..300u64 {
            let mut lcg = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let mut rng = || {
                lcg = lcg
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((lcg >> 33) as usize) % 1000
            };
            let mut logits = vec![0.0f32; t * num_classes];
            for v in logits.iter_mut() {
                // mix of tame and clamp-extreme logits
                *v = (rng() as f32 / 1000.0) * 20.0 - 10.0;
            }
            let (loss, _) = ctc_loss_and_grad(&logits, &targets, num_classes, blank);
            assert!(
                !loss.is_finite() || loss >= 0.0,
                "seed {seed}: CTC loss must be ≥ 0 (or +inf for impossible alignments), got {loss}"
            );
        }
    }
}