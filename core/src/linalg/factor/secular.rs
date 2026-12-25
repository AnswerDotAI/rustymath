//! The roots of a secular equation. Divide and conquer solves one for each eigenvalue or singular value of a rank-one update. Each root lies between two poles, or above the largest pole for the last root. A root is held as one of its poles, `shift`, and its distance `mu` from that pole. The distance from the nearer pole then keeps its full relative accuracy, even for a root very close to the pole. The search brackets the root, narrows the bracket by halving, then refines it by a secant method on the function's rational shape, falling back to bisection. The search follows faer's root search in `tridiag_evd.rs`, with its `secular_eq` and `batch_secular_eq`. See `THIRD-PARTY.md`.
use super::*;

/// The roots of the increasing function `f`, each as `(shift, mu)`: one between each pair of consecutive poles, and the last between the largest pole and `bound`. [`root`] says what `f` and `four` evaluate.
pub(super) fn roots<R: Native>(f: impl Fn(R, R) -> R + Sync, four: impl Fn([R; 4], [R; 4]) -> [R; 4] + Sync, poles: &[R], bound: R) -> Vec<(R, R)> {
    let mut roots = vec![(R::zero(), R::zero()); poles.len()];
    crate::parallel::split(&mut roots, 1, &|first, out| {
        for (t, slot) in (first..).zip(out) { *slot = root(&f, &four, poles[t], poles.get(t + 1).copied().unwrap_or(bound), t + 1 == poles.len()) }
        true
    });
    roots
}

/// Replaces `z` with Gu and Eisenstat's: the vector for which the computed roots are exact, which makes the vectors built from it orthogonal. Each item keeps its sign. `distance(t, s)` is how far root `s` lies from pole `t`, and `ratio(t, s)` divides that by how far pole `s` lies from it.
pub(super) fn refine<R: Native>(z: &mut [R], distance: impl Fn(usize, usize) -> R + Sync, ratio: impl Fn(usize, usize) -> R + Sync) {
    let k = z.len();
    crate::parallel::split(z, 1, &|first, out| {
        for (t, z) in (first..).zip(out) {
            let size = (0..k).filter(|&s| s != t).fold(distance(t, t), |product, s| product * ratio(t, s)).abs().sqrt();
            *z = if *z < R::zero() { -size } else { size };
        }
        true
    });
}

/// The root of the increasing function `f` between the poles `left` and `right`, as `(shift, mu)`: the root is `shift + mu`, where `shift` is `left` or `right`. `f(shift, mu)` evaluates the function at `shift + mu`, and `four` evaluates it at four such points at once. For the `last` root, `right` bounds the root from above and isn't a pole.
fn root<R: Native>(f: impl Fn(R, R) -> R, four: impl Fn([R; 4], [R; 4]) -> [R; 4], left: R, right: R, last: bool) -> (R, R) {
    let (zero, one, two, eight, half, eps) = (R::zero(), R::one(), R::narrow(2.0), R::narrow(8.0), R::narrow(0.5), R::epsilon());
    let width = right - left;
    let half_w = width * half;
    let (shift, from_left, mut lo, mut f_lo, mut hi, mut f_hi, mut outer_mu, mut outer_f, probe_far) = if last {
        (left, true, zero, R::neg_infinity(), width, zero, width, zero, Some(width))
    } else {
        let [f_l, f_r, f_lq, f_rq] = four([left, right, left, right], [half_w, -half_w, half_w * half, -half_w * half]);
        if f_l == zero || (f_l <= zero) != (f_r <= zero) { return (left, half_w); }
        if f_r == zero { return (right, -half_w); }
        if f_l > zero {
            if f_lq == zero { return (left, half_w * half); }
            if f_lq < zero { (left, true, half_w * half, f_lq, half_w, f_l, half_w, f_l, None) }
            else { (left, true, zero, R::neg_infinity(), half_w * half, f_lq, half_w, f_l, Some(half_w * half)) }
        } else {
            if f_rq == zero { return (right, -half_w * half); }
            if f_rq > zero { (right, false, -half_w, f_r, -half_w * half, f_rq, -half_w, f_r, None) }
            else { (right, false, -half_w * half, f_rq, zero, R::infinity(), -half_w, f_r, Some(-half_w * half)) }
        }
    };
    // Four points between the pole and `far` narrow the bracket at once.
    if let Some(far) = probe_far {
        let probes = [far * R::narrow(1.0 / 256.0), far * R::narrow(1.0 / 16.0), far * R::narrow(0.25), far * half];
        let values = four([shift; 4], probes);
        let mut i = 0;
        for (k, (&mu, &v)) in probes.iter().zip(&values).enumerate() {
            if v == zero { return (shift, mu); }
            if from_left && v < zero { (lo, f_lo, i) = (mu, v, k + 1); } else if !from_left && v > zero { (hi, f_hi, i) = (mu, v, k + 1); }
        }
        if i < 4 {
            if i + 1 < 4 { (outer_mu, outer_f) = (probes[i + 1], values[i + 1]); }
            if from_left { (hi, f_hi) = (probes[i], values[i]); } else { (lo, f_lo) = (probes[i], values[i]); }
        } else if last { f_hi = f(left, width); }
    }
    // Up to five halvings, geometric where both ends lie away from the pole.
    for _ in 0..5 {
        if hi - lo <= two * eps * lo.abs().max(hi.abs()) { break; }
        let mut m = lo.abs().sqrt() * hi.abs().sqrt();
        if lo < zero { m = -m }
        if !(m > lo && m < hi) { m = (lo + hi) * half; if m == lo || m == hi { break; } }
        let f_m = f(shift, m);
        if f_m == zero { return (shift, m); }
        if f_m > zero { (outer_mu, outer_f, hi, f_hi) = (hi, f_hi, m, f_m); } else { (outer_mu, outer_f, lo, f_lo) = (lo, f_lo, m, f_m); }
    }
    // Refine by secant on the rational model `f ≈ a/mu + b`, tightening `[lo, hi]` directly and falling back to bisection on stalls, overshoots, or out-of-bracket steps.
    let (mut mu, mut mu_prev, mut f_mu, mut f_prev) = if lo == zero { (hi, outer_mu, f_hi, outer_f) }
    else if hi == zero { (lo, outer_mu, f_lo, outer_f) }
    else { (lo, hi, f_lo, f_hi) };
    if f_prev.abs() < f_mu.abs() {
        std::mem::swap(&mut f_prev, &mut f_mu);
        std::mem::swap(&mut mu_prev, &mut mu);
    }
    let mut bisect = true;
    for _ in 0..64 {
        if f_mu == zero || (mu - mu_prev).abs() <= eight * eps * mu.abs().max(mu_prev.abs()) { bisect = false; break; }
        if (f_mu - f_prev).abs() <= eps * f_mu.abs().max(f_prev.abs()) { break; }
        let a = (f_mu - f_prev) * (mu_prev * mu) / (mu_prev - mu);
        let b = f_mu - a / mu;
        let next = -a / b;
        if !(next > lo && next < hi) { break; }
        let f_next = f(shift, next);
        if f_next == zero { return (shift, next); }
        if f_next < zero { lo = next }
        else { hi = next }
        (mu_prev, f_prev, mu, f_mu) = (mu, f_mu, next, f_next);
        if f_mu.abs() > f_prev.abs() {
            // The step overshot. Steps of the model's other branch look for the root's other side before bisection takes over.
            let mut k = one;
            for _ in 0..4 {
                let opposite = -a / (k * f_next + b);
                if opposite > lo && opposite < hi {
                    let f_opposite = f(shift, opposite);
                    if f_next < zero && f_opposite >= zero { hi = opposite; break; }
                    if f_next > zero && f_opposite <= zero { lo = opposite; break; }
                }
                k = k * two;
            }
            break;
        }
    }
    if bisect {
        while hi - lo > two * eps * lo.abs().max(hi.abs()) {
            let m = (lo + hi) * half;
            if m == lo || m == hi { break; }
            let f_m = f(shift, m);
            if f_m == zero { return (shift, m); }
            if f_m > zero { hi = m } else { lo = m }
        }
        mu = (lo + hi) * half;
        if mu == zero { mu = if lo == zero { hi } else { lo }; }
    }
    (shift, mu)
}
