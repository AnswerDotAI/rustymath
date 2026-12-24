//! The SVD, as LAPACK's `dgebrd`/`zgebrd`, `dorgbr`/`zungbr` and `dbdsqr` compute it. Householder reflections from the left and the right reduce the matrix to a real upper bidiagonal one. The Golub-Kahan form of the QR algorithm then drives its superdiagonal to zero. Each rotation of two columns of the bidiagonal matrix also rotates two rows of Vᵀ, and each rotation of two rows rotates two rows of Uᵀ, so the rotations read contiguous memory, as `eigen`'s do. Each right reflection of a complex matrix maps the conjugate of its row, as in LAPACK's `zgebrd`. The same sweeps then diagonalise its real bidiagonal matrix, rotating complex rows by real rotations. A wide matrix is replaced by its conjugate transpose, which `tall_svd` reduces first where it is tall.
//!
//! Above `SVD_SPLIT` columns, divide and conquer gives the bidiagonal matrix's singular vectors, and the reflections apply to them without forming Q, as LAPACK's `dbdsdc` and `dormbr` do. The recursion, the deflation and the arrow matrix's SVD follow faer's `bidiag_svd.rs`, and share `secular::root` with `eigen`'s divide and conquer. See `THIRD-PARTY.md`.
use super::{eigen::Source, *};

/// The native thin SVD `a = U Σ Vᴴ` of the finite, nonempty `m`×`n` matrix `a`, which `Tiled::svd` uses off macOS, as `(U, s, V)`. It gives the singular vectors only where `vectors` is true, and `None` where the QR algorithm doesn't converge.
pub(in crate::linalg) fn native<T: Tiled>(a: &[T], [m, n]: [usize; 2], vectors: bool) -> Option<(Vec<T>, Vec<T::Real>, Vec<T>)> where
    T::Real: Tiled<Real = T::Real> {
    if m < n {
        // The conjugate transpose's SVD is V Σ Uᴴ. `tall_svd` reduces it first where it's tall.
        let (u, s, v) = tall_svd(&adjoint(a, m, n), [n, m], vectors)?;
        return Some((v, s, u));
    }
    bidiagonal_svd(a, [m, n], vectors)
}

/// The SVD of the finite `m`×`n` matrix `a`, where `m` is at least `n`, through its bidiagonal form B, as `native` gives it. Singular values descend. With vectors and more than `SVD_SPLIT` columns, divide and conquer gives B's singular vectors, and the reflections then apply to them. Otherwise the QR algorithm rotates the reflections' Q into B's singular vectors. `None` where the QR algorithm doesn't converge.
fn bidiagonal_svd<T: Tiled>(a: &[T], [m, n]: [usize; 2], vectors: bool) -> Option<(Vec<T>, Vec<T::Real>, Vec<T>)> where T::Real: Tiled<Real = T::Real> {
    let mut w = a.to_vec();
    let scale = safe_scale(a);
    if let Some(c) = scale { for x in &mut w { *x = x.mul_real(c) } }
    let (mut d, mut e, left, right) = bidiagonalize(&mut w, [m, n]);
    // The Wilkinson shift and the rotations that chase it form fourth powers of `d` and `e`. Those overflow or underflow where `safe_scale` leaves the matrix alone, unless the largest of `d` and `e` lies between 1 and 2.
    let top = greatest(&d, |x: T::Real| x.abs()).max(greatest(&e, |x: T::Real| x.abs()));
    let unit = if top > T::Real::zero() && top.is_finite() { unit_scale(top) } else { None };
    if let Some(u) = unit { for x in d.iter_mut().chain(&mut e) { *x = *x * u } }
    // Divide and conquer scales each block by its own largest item, so it would take a block of rounding noise for data.
    let small = negligible(d.iter().chain(&e).map(|x| x.abs()));
    for x in d.iter_mut().chain(&mut e).filter(|x| x.abs() <= small) { *x = T::Real::zero() }
    let unscaled = |d: &[T::Real]| d.iter().map(|&x| [scale, unit].iter().flatten().fold(x, |x, &c| x / c)).collect();
    if vectors && n > SVD_SPLIT {
        // [Bᵀ; 0] = U' [Σ; 0] V'ᵀ, so B's left singular vectors are the columns of V', and its right ones the first n items of the columns of U'.
        e.push(T::Real::zero());
        let (upt, vpt) = conquer(&mut d, &mut e, SVD_SPLIT)?;
        let mut u: Vec<T> = (0..m * n).map(|ij| if ij < n * n { T::from_real(vpt[ij % n * n + ij / n]) } else { T::zero() }).collect();
        left_reflections(&w, &left, [m, n]).apply(&mut u, n);
        let mut v: Vec<T> = (0..n * n).map(|ij| T::from_real(upt[ij % n * (n + 1) + ij / n])).collect();
        blocked(&w, &right, n).apply(&mut v[n..], n);
        return Some((u, unscaled(&d), v));
    }
    let (mut ut, mut vt) = (Vec::new(), Vec::new());
    if vectors {
        ut = transpose(&left_reflections(&w, &left, [m, n]).q(), m, n);
        vt = reflections(&w, &right, n);
    }
    let order = golub_kahan(&mut d, &mut e, &mut ut, &mut vt)?;
    let s = unscaled(&rows_at(&d, 1, &order));
    if !vectors { return Some((Vec::new(), s, Vec::new())); }
    let u = (0..m * n).map(|ij| ut[order[ij % n] * m + ij / n]).collect();
    let v = (0..n * n).map(|ij| vt[order[ij % n] * n + ij / n]).collect();
    Some((u, s, v))
}

/// Reduces the `m`×`n` matrix `w`, where `m` is at least `n`, to real upper bidiagonal form, and gives its diagonal, its superdiagonal and the τ of each left and right reflection, each `I - τ v vᴴ` as `reflector` makes it. Each left reflection applies as its conjugate transpose and maps a column. Each right reflection maps the conjugate of a row, then applies from the right. Each left reflection's vector stays below the diagonal in its column, and each right reflection's beyond the superdiagonal in its row, each with its leading 1 left out. Each step makes one pass over the rows below its own. The pass applies both of its reflections to each row, then adds the row's part of the next step's `vᴴ A`. `eigen::summed_rows` splits each pass's rows across threads.
fn bidiagonalize<T: Tiled>(w: &mut [T], [m, n]: [usize; 2]) -> (Vec<T::Real>, Vec<T::Real>, Vec<T>, Vec<T>) {
    let zero = T::Real::zero();
    let (mut d, mut left) = (vec![zero; n], vec![T::zero(); n]);
    let (mut e, mut right) = (vec![zero; n.saturating_sub(1)], vec![T::zero(); n.saturating_sub(1)]);
    if n == 0 { return (d, e, left, right); }
    // Before step k, `column` holds column k from row k down, and `y` the sum over the rows below row k of each one's items after column k, times the conjugate of its item in column k.
    let (mut column, mut next) = (vec![T::zero(); m], vec![T::zero(); m]);
    let (mut y, mut next_y, mut z) = (vec![T::zero(); n], vec![T::zero(); n], vec![T::zero(); n]);
    let mut parts = Vec::new();
    for i in 0..m { column[i] = w[i * n] }
    eigen::summed_rows(&mut w[n..], n, m - 1, &mut y[..n - 1], &mut parts, |i, row, sums| axpy(sums, column[i + 1].conj(), &row[1..]));
    for k in 0..n {
        let width = n - k - 1;
        let x = &mut column[..m - k];
        let x0 = x[0];
        let tau = reflector(x);
        (left[k], d[k]) = (tau, x[0].re());
        let (head, rest) = w.split_at_mut((k + 1) * n);
        let pivot = &mut head[k * n + k + 1..];
        // vᴴ A on the columns after k, where v is 1 at row k, is row k plus `y` times the conjugate of the factor by which `reflector` scaled v. The reflection applies as `I - τ̄ v vᴴ`.
        let z = &mut z[..width];
        if tau != T::zero() {
            z.copy_from_slice(pivot);
            axpy(z, (x0 - x[0]).reciprocal().conj(), &y[..width]);
            axpy(pivot, -tau.conj(), z);
        }
        // The right reflection zeroes row k beyond the superdiagonal. It maps the conjugate of the row.
        if width > 0 { for p in pivot.iter_mut() { *p = p.conj() } }
        let tau_r = if width > 0 { reflector(pivot) } else { T::zero() };
        if width > 0 { (right[k], e[k]) = (tau_r, pivot[0].re()) }
        let sums = &mut next_y[..width.saturating_sub(1)];
        sums.fill(T::zero());
        let (x, z, pivot) = (&*x, &*z, &*pivot);
        eigen::summed_rows(rest, n, m - k - 1, sums, &mut parts, |j, row, sums| {
            row[k] = x[j + 1];
            if width == 0 { return; }
            let r = &mut row[k + 1..];
            if tau != T::zero() { axpy(r, -(tau.conj() * x[j + 1]), z) }
            if tau_r != T::zero() {
                // r ← r (I - τ v vᴴ).
                let s = tau_r * (r[0] + dot(&r[1..], &pivot[1..]));
                r[0] = r[0] - s;
                axpyc(&mut r[1..], -s, &pivot[1..]);
            }
            if j > 0 { axpy(sums, r[0].conj(), &r[1..]) }
        });
        if width > 0 { for (j, row) in rest.chunks_exact(n).enumerate() { next[j] = row[k + 1] } }
        std::mem::swap(&mut column, &mut next);
        std::mem::swap(&mut y, &mut next_y);
    }
    (d, e, left, right)
}

/// The left reflections that `bidiagonalize` leaves in `w`, in QR's blocked form.
fn left_reflections<T: Tiled>(w: &[T], taus: &[T], [m, n]: [usize; 2]) -> Reflections<T> {
    Reflections { m, blocks: blocks_of(&taus[..n], qr_block(n), |k0, k1| transposed(w, n, k0, k1)) }
}

/// Drives the superdiagonal `e` of the real upper bidiagonal matrix with diagonal `d` to zero, leaving its singular values in `d`, and gives the order that sorts them to descend. Each rotation of two of its columns also rotates the same two rows of `vt`, and each rotation of two rows the same rows of `ut`, when they hold vectors. Rows of either may be longer than `n`. `None` where it doesn't converge.
fn golub_kahan<T: Scalar>(d: &mut [T::Real], e: &mut [T::Real], ut: &mut [T], vt: &mut [T]) -> Option<Vec<usize>> {
    let n = d.len();
    let (m, w, vectors) = (ut.len() / n, vt.len() / n, !vt.is_empty());
    let zero = T::Real::zero();
    let small = negligible(d.iter().chain(e.iter()).map(|x| x.abs()));
    let (mut end, mut sweeps) = (n, 0);
    while end > 1 {
        if e[end - 2].abs() <= small {
            e[end - 2] = zero;
            end -= 1;
            continue;
        }
        // The unreduced block that ends at `end` starts after the last negligible superdiagonal item before it.
        let mut start = end - 2;
        while start > 0 && !(e[start - 1].abs() <= small) { start -= 1 }
        if start > 0 { e[start - 1] = zero }
        sweeps += 1;
        if sweeps > 30 * n { return None; }
        if let Some(i) = (start..end - 1).find(|&i| d[i].abs() <= small) {
            // Rotations of row i with each later row zero its superdiagonal item, leaving a singular value of 0.
            let mut f = e[i];
            (d[i], e[i]) = (zero, zero);
            for j in i + 1..end {
                let (c, s, r) = givens(d[j], f);
                d[j] = r;
                if j + 1 < end { (f, e[j]) = (-s * e[j], c * e[j]) }
                if vectors {
                    let (ri, rj) = two_rows(ut, m, i, j);
                    rotate(rj, ri, c, -s);
                }
            }
            continue;
        }
        // The Wilkinson shift: the eigenvalue of BᵀB's trailing 2×2 block nearer its last diagonal item.
        let (a, b) = (end - 2, end - 1);
        let t00 = d[a] * d[a] + if a > start { e[a - 1] * e[a - 1] } else { zero };
        let (t11, t01) = (d[b] * d[b] + e[a] * e[a], d[a] * e[a]);
        let half = (t00 - t11) / (T::Real::one() + T::Real::one());
        let delta = plain_hypot(half, t01);
        let denominator = half + if half < zero { -delta } else { delta };
        let mu = if denominator == zero { t11 } else { t11 - t01 * t01 / denominator };
        let (mut y, mut z) = (d[start] * d[start] - mu, d[start] * e[start]);
        for k in start..end - 1 {
            // A rotation of columns k and k + 1 zeroes z, the bulge at (k - 1, k + 1), or starts the chase.
            let (c, s, r) = givens(y, z);
            if k > start { e[k - 1] = r }
            (d[k], e[k]) = (c * d[k] + s * e[k], c * e[k] - s * d[k]);
            let bulge = s * d[k + 1];
            d[k + 1] = c * d[k + 1];
            if vectors {
                let (p, q) = two_rows(vt, w, k, k + 1);
                rotate(p, q, c, -s);
            }
            // A rotation of rows k and k + 1 zeroes the bulge at (k + 1, k), and makes one at (k, k + 2).
            let (c, s, r) = givens(d[k], bulge);
            d[k] = r;
            (e[k], d[k + 1]) = (c * e[k] + s * d[k + 1], c * d[k + 1] - s * e[k]);
            if k + 2 < end { (y, z, e[k + 1]) = (e[k], s * e[k + 1], c * e[k + 1]) }
            if vectors {
                let (p, q) = two_rows(ut, m, k, k + 1);
                rotate(p, q, c, -s);
            }
        }
    }
    for (k, x) in d.iter_mut().enumerate().filter(|(_, x)| **x < zero) { *x = -*x; for y in &mut vt[k * w..(k + 1) * w] { *y = -*y } }
    Some(order_by(n, |k| -d[k]))
}

/// The plane rotation `(c, s)` that takes `(p, q)` to `(r, 0)`, with `c p - s q = r` and `s p + c q = 0`. `rotate` applies it to two rows.
fn plane<R: Native>(p: R, q: R) -> (R, R) {
    let (zero, one) = (R::zero(), R::one());
    if q == zero { return (if p < zero { -one } else { one }, zero); }
    if p == zero { return (zero, if q < zero { one } else { -one }); }
    let (big, small, flip) = if p.abs() > q.abs() { (p, q, false) } else { (q, p, true) };
    let t = small / big;
    let u = t.mla::<FUSED>(t, one).sqrt();
    let r = (if big < zero { -u } else { u }).recip();
    if flip { (t * r, -r) } else { (r, -t * r) }
}

/// The SVD of the (n+1)×n lower bidiagonal matrix with diagonal `d` and subdiagonal `sub`, each of n items, by divide and conquer. Its singular values replace `d`, in descending order, and `sub` is overwritten. It gives Uᵀ, (n+1)×(n+1), and Vᵀ, n×n, each holding one singular vector in each row. A matrix of at most `leaf` columns, or 2, is a leaf, which `qr_leaf` solves. `None` where the QR algorithm doesn't converge in a leaf.
fn conquer<R: Native + Tiled<Real = R>>(d: &mut [R], sub: &mut [R], leaf: usize) -> Option<(Vec<R>, Vec<R>)> {
    let n = d.len();
    let largest = d.iter().chain(sub.iter()).fold(R::zero(), |m, x| m.max(x.abs()));
    if largest == R::zero() { return Some((identity(n + 1), identity(n))); }
    for x in d.iter_mut().chain(sub.iter_mut()) { *x = *x / largest }
    let vectors = if n <= leaf.max(2) { qr_leaf(d, sub)? } else { halved(d, sub, leaf)? };
    for x in d.iter_mut() { *x = *x * largest }
    Some(vectors)
}

/// `conquer` for a scaled matrix that isn't a leaf.
///
/// Column k splits the matrix. Its diagonal item α and subdiagonal item β leave a (k+1)×k matrix above and to the left of them, and a (rem+1)×rem one below and to the right. In the halves' singular vectors, the matrix is an arrow matrix M: a first column z, and a diagonal of the halves' singular values. M's SVD comes from one secular equation for each singular value, as in `eigen::merge`.
fn halved<R: Native + Tiled<Real = R>>(d: &mut [R], sub: &mut [R], leaf: usize) -> Option<(Vec<R>, Vec<R>)> {
    let (n, zero, one) = (d.len(), R::zero(), R::one());
    let (k, rem) = (n / 2, n - n / 2 - 1);
    let (alpha, beta) = (d[k], sub[k]);
    let (u1, v1) = conquer(&mut d[..k], &mut sub[..k], leaf)?;
    let (u2, v2) = conquer(&mut d[k + 1..], &mut sub[k + 1..], leaf)?;
    // q1 and q2 are the halves' left singular vectors with no singular value.
    let (w1, w2) = (k + 1, rem + 1);
    let ((u1, q1), (u2, q2)) = (u1.split_at(k * w1), u2.split_at(rem * w2));
    let (al, bp) = (alpha * q1[k], beta * q2[0]);
    let r0 = al.mla::<FUSED>(al, bp * bp).sqrt();
    let (c0, s0) = if r0 == zero { (one, zero) } else { (al / r0, bp / r0) };
    // M's diagonal: r0, then the halves' singular values. Its first column z: r0, then α times the last item of each of the upper half's left singular vectors, then β times the first item of each of the lower half's.
    d.copy_within(..k, 1);
    d[0] = r0;
    let z = sub;
    z[0] = r0;
    for j in 1..=k { z[j] = alpha * u1[(j - 1) * w1 + k] }
    for j in k + 1..n { z[j] = beta * u2[(j - k - 1) * w2] }
    let (outer, turns0, turns) = deflate(d, z, k);
    let (mut um, mut vm) = arrow(d, z, &outer);
    // Undo the deflating rotations: each turned two rows of M, so it turns the same items of M's singular vectors back.
    let turn = |rows: &mut [R], (a, b): (usize, usize), (c, s): (R, R)| {
        for row in rows.chunks_exact_mut(n) { (row[b], row[a]) = (c * row[b] - s * row[a], c * row[a] + s * row[b]) }
    };
    for &(i, c, s) in turns.iter().rev() { for m in [&mut um, &mut vm] { turn(m, (outer[i - 1], outer[i]), (c, s)) } }
    for &(i, c, s) in turns0.iter().rev() { turn(&mut um, (0, i), (c, s)) }
    // The whole matrix's singular vectors are M's, times the halves' put together, where M's item 0 stands for c0 q1 over s0 q2 in U, and for the unit vector at row k in V.
    let joined = |out: &mut [R], ld: usize, m: &[R], (first, a): (&[R], usize), (second, b): (&[R], usize)| {
        let m = Matrix::rows(m, n);
        R::gemm(out, ld, m.offset(0, 1), Matrix::rows(first, a), [n, k, a], one, zero);
        R::gemm(&mut out[w1..], ld, m.offset(0, w1), Matrix::rows(second, b), [n, rem, b], one, zero);
    };
    let (mut ut, mut vt) = (vec![zero; (n + 1) * (n + 1)], vec![zero; n * n]);
    joined(&mut ut, n + 1, &um, (u1, w1), (u2, w2));
    joined(&mut vt, n, &vm, (&v1, k), (&v2, rem));
    for (row, m) in ut.chunks_exact_mut(n + 1).zip(um.chunks_exact(n)) {
        axpy(&mut row[..w1], c0 * m[0], q1);
        axpy(&mut row[w1..], s0 * m[0], q2);
    }
    for (row, m) in vt.chunks_exact_mut(n).zip(vm.chunks_exact(n)) { row[k] = m[0] }
    // U's last column is the left singular vector with no singular value.
    for (x, q) in ut[n * (n + 1)..].iter_mut().zip(q1.iter().map(|&q| -s0 * q).chain(q2.iter().map(|&q| c0 * q))) { *x = q }
    Some((ut, vt))
}

/// `conquer` for a leaf of the recursion. Rotations of the last row with each row above it, from the bottom, move its subdiagonal item up and out, leaving a square lower bidiagonal matrix. That matrix is the transpose of an upper one, whose row rotations act on V, and whose column rotations act on the rows of Uᵀ.
fn qr_leaf<R: Native + Tiled<Real = R>>(d: &mut [R], sub: &mut [R]) -> Option<(Vec<R>, Vec<R>)> {
    let (n, w) = (d.len(), d.len() + 1);
    let (mut ut, mut vt) = (identity(w), identity(n));
    let mut bulge = sub[n - 1];
    sub[n - 1] = R::zero();
    for i in (0..n).rev() {
        let (c, s) = plane(d[i], bulge);
        d[i] = c * d[i] - s * bulge;
        if i > 0 { (bulge, sub[i - 1]) = (s * sub[i - 1], c * sub[i - 1]) }
        let (row, last) = two_rows(&mut ut, w, i, n);
        rotate(row, last, c, s);
    }
    let mut order = golub_kahan::<R>(d, &mut sub[..n - 1], &mut vt, &mut ut[..n * w])?;
    d.copy_from_slice(&rows_at(d, 1, &order));
    let vt = rows_at(&vt, n, &order);
    order.push(n);
    Some((rows_at(&ut, w, &order), vt))
}

/// Deflates the arrow matrix with diagonal `d` and first column `z`, whose items 1 to `k` and `k + 1` onward each descend. A negligible item of z leaves its singular value and vectors unchanged. A rotation moves into `z[0]` the part of z at a negligible singular value, and into `z[i - 1]` the part of z at a singular value equal to its neighbour's. It sorts the items, and gives the permutation of M's rows that it applied, then the rotations of each kind as `(i, c, s)`.
fn deflate<R: Native>(d: &mut [R], z: &mut [R], k: usize) -> (Vec<usize>, Vec<(usize, R, R)>, Vec<(usize, R, R)>) {
    let (n, zero) = (d.len(), R::zero());
    let largest = |x: &[R]| x.iter().fold(zero, |m, v| m.max(v.abs()));
    let (max_d, max_z) = (largest(&d[1..]), largest(z));
    let (eps, small) = (R::epsilon(), R::min_positive_value());
    let strict = (eps * max_d).max(small);
    let coarse = R::narrow(8.0) * eps * max_d.max(max_z);
    if d[0] < coarse { (d[0], z[0]) = (coarse, coarse) }
    for x in &mut z[1..] { if x.abs() < strict { *x = zero } }
    let mut turns0 = Vec::new();
    for i in 1..n {
        let (p, q) = (z[0], z[i]);
        if d[i] < coarse && (p != zero || q != zero) {
            let (c, s) = plane(p, q);
            let r = c * p - s * q;
            (z[0], d[0], z[i]) = (r, r, zero);
            turns0.push((i, c, s));
        }
    }
    let total = z[1..].iter().all(|x| x.abs() < small);
    // `perm` lists the zero singular values, then merges the halves' into descending order.
    let mut perm = vec![0; n];
    let mut p = 1;
    for i in 1..n {
        if d[i].abs() < small {
            perm[p] = i;
            p += 1;
        }
    }
    let (mut i, mut j) = (1, k + 1);
    for slot in &mut perm[p..] {
        if i > k || (j < n && d[i] < d[j]) {
            *slot = j;
            j += 1;
        } else {
            *slot = i;
            i += 1;
        }
    }
    if total {
        for i in 1..n { if d[perm[i]].abs() < small || d[perm[i]] > d[0] { perm[i - 1] = perm[i] } else { perm[i - 1] = 0; break; } }
    }
    // Swaps put d into ascending order, from the end of `perm`, recording each swap.
    let (mut real_ind, mut real_col, mut swaps): (Vec<usize>, Vec<usize>, Vec<usize>) = ((0..n).collect(), (0..n).collect(), (0..n).collect());
    let start = if total { 0 } else { 1 };
    for i in start..n {
        let pi = perm[n - i - 1 + start];
        let j = real_col[pi];
        d.swap(i, j);
        if i != 0 && j != 0 { z.swap(i, j) }
        swaps[i] = j;
        let real_i = real_ind[i];
        (real_col[real_i], real_col[pi], real_ind[j], real_ind[i]) = (j, i, real_i, pi);
    }
    z[0] = d[0];
    let mut outer: Vec<usize> = (0..n).collect();
    for (i, &j) in swaps.iter().enumerate() { outer.swap(i, j) }
    let mut i = n - 1;
    while i > 0 && (d[i].abs() < small || z[i].abs() < small) { i -= 1 }
    let mut turns = Vec::new();
    while i > 1 {
        if d[i] - d[i - 1] < strict {
            let (p, q) = (z[i - 1], z[i]);
            if p != zero || q != zero {
                let (c, s) = plane(p, q);
                (z[i - 1], z[i]) = (c * p - s * q, zero);
                turns.push((i, c, s));
            }
            d[i - 1] = d[i];
        }
        i -= 1;
    }
    (outer, turns0, turns)
}

/// The SVD of the deflated n×n arrow matrix M with diagonal `d` and first column `z`, where `d[0]` equals `z[0]`. Its singular values replace `d`, in descending order. It gives the rows of Uᵀ and of Vᵀ, each n×n, with their items in the order of M's rows before `deflate` permuted them by `outer`.
fn arrow<R: Native + Tiled<Real = R>>(d: &mut [R], z: &[R], outer: &[usize]) -> (Vec<R>, Vec<R>) {
    let (n, zero, one) = (d.len(), R::zero(), R::one());
    d[0] = zero;
    // `deflate` leaves `z[0]` nonzero, so item 0 is kept.
    let kept: Vec<usize> = (0..n).filter(|&i| z[i] != zero).collect();
    let (mut zk, dk): (Vec<R>, Vec<R>) = kept.iter().map(|&i| (z[i], d[i])).unzip();
    // Each singular value σ is a root of the secular equation 1 + Σ zᵢ²/((dᵢ - σ)(dᵢ + σ)) = 0, between consecutive dᵢ, or above the last.
    let f = |shift: R, mu: R| zk.iter().zip(&dk).fold(one, |s, (&c, &di)| s + (c / ((di - shift) - mu)) * (c / ((di + shift) + mu)));
    let four = |shift: [R; 4], mu: [R; 4]| {
        let mut s = [one; 4];
        for (&c, &di) in zk.iter().zip(&dk) { for t in 0..4 { s[t] = s[t] + c * c / (((di - shift[t]) - mu[t]) * ((di + shift[t]) + mu[t])) } }
        s
    };
    let roots = if zk.len() == 1 { vec![(z[0], zero)] } else { secular::roots(f, four, &dk, dk[dk.len() - 1] + euclidean(z)) };
    // σₛ + dₜ and σₛ - dₜ, whose product is how far root s's square lies from pole t's.
    let parts = |t: usize, s: usize| { let (shift, mu) = roots[s]; ((shift + mu) + dk[t], mu + (shift - dk[t])) };
    let distance = |t, s| { let (sum, difference) = parts(t, s); sum * difference };
    secular::refine(&mut zk, distance, |t, s| {
        let (sum, difference) = parts(t, s);
        (sum / (dk[s] + dk[t])) * (difference / (dk[s] - dk[t]))
    });
    let mut values: Vec<(R, Source)> = roots.iter().zip(&zk).enumerate()
        .map(|(t, (&(shift, mu), &z))| (shift + mu, if z == zero { Source::Deflated(kept[t]) } else { Source::Root(t) })).collect();
    values.extend((0..n).filter(|&i| z[i] == zero).map(|i| (d[i], Source::Deflated(i))));
    values.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
    let (mut ut, mut vt) = (vec![zero; n * n], vec![zero; n * n]);
    let mut rows: Vec<(&mut [R], &mut [R])> = ut.chunks_exact_mut(n).zip(vt.chunks_exact_mut(n)).collect();
    crate::parallel::split(&mut rows, 1, &|first, rows| {
        for ((_, source), (u, v)) in values[first..].iter().zip(rows) {
            match *source {
                Source::Deflated(i) => (u[outer[i]], v[outer[i]]) = (one, one),
                Source::Root(t) => {
                    let (shift, mu) = roots[t];
                    for ((&i, &di), &z) in kept.iter().zip(&dk).zip(&zk) {
                        let x = z / ((di - shift) - mu) / (di + (shift + mu));
                        (u[outer[i]], v[outer[i]]) = (x, di * x);
                    }
                    v[outer[0]] = -one;
                    for row in [&mut **u, &mut **v] { let norm = euclidean(row); for x in row { *x = *x / norm } }
                }
            }
        }
        true
    });
    for (x, &(value, _)) in d.iter_mut().zip(&values) { *x = value }
    (ut, vt)
}
