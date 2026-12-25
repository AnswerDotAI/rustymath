//! The symmetric and Hermitian eigen problems, as LAPACK's `dsytrd`/`zhetrd`, `dorgtr`/`zungtr`, `dsteqr` and `dstedc` solve them. Householder reflections reduce the matrix to a real symmetric tridiagonal one. Up to `EIGH_CONQUER` rows, implicit QL iterations with Wilkinson shifts diagonalise the tridiagonal matrix, rotating the rows of Qᵀ into the rows of Vᵀ. Larger tridiagonal matrices go to divide and conquer, which builds their eigenvectors through matrix products. The reflections then turn those eigenvectors into V. Eigenvalues alone take implicit QL without rotations, at any size. Every reflection and rotation acts on contiguous rows. The reduction works on the upper triangle. A Hermitian matrix's reduction conjugates wherever it reads a row of the upper triangle as the column below the diagonal. Either solver then runs unchanged on the real tridiagonal matrix that the reduction leaves. Divide and conquer's deflation and merge follow faer's `divide_and_conquer_recurse` in `tridiag_evd.rs`. See `THIRD-PARTY.md`.
use super::*;

/// The native eigen decomposition of the nonempty Hermitian `n`×`n` matrix whose finite lower triangle `a` holds, which `Tiled::eigh` uses off macOS. A matrix whose largest item lies outside the safe range first scales by a power of two. Its eigenvalues then scale back exactly.
pub(in crate::linalg) fn native<T: Tiled>(a: &[T], n: usize, vectors: bool) -> Option<Eigh<T>> where T::Real: Tiled<Real = T::Real> {
    // Row i of `w` holds the conjugate of column i of `a`'s lower triangle, from the diagonal on: row i of the matrix's upper triangle. The rest of `w` is zero.
    let mut w = adjoint(a, n, n);
    for i in 0..n { for x in &mut w[i * n..i * n + i] { *x = T::zero() } }
    let scale = safe_scale(&w);
    if let Some(s) = scale { for x in &mut w { *x = x.mul_real(s) } }
    let (mut d, mut e, taus) = tridiagonal(&mut w, n);
    let vt = if !vectors {
        // Values alone need no rotations, so QL takes O(n²) time after the reduction, at any size.
        implicit_ql::<T>(&mut d, &mut e, &mut [], n)?;
        Vec::new()
    } else if n > EIGH_CONQUER {
        // Divide and conquer gives the tridiagonal matrix's eigenvectors as the rows of Sᵀ. The reflections then turn S into V = Q S in place, acting on its rows 1 to n - 1.
        let st = conquer(&mut d, &mut e[..n - 1], EIGH_CONQUER)?;
        let s: Vec<T> = st.into_iter().map(T::from_real).collect();
        let mut v = transpose(&s, n, n);
        blocked(&w, &taus, n).apply(&mut v[n..], n);
        transpose(&v, n, n)
    } else {
        let mut vt = reflections(&w, &taus, n);
        implicit_ql(&mut d, &mut e, &mut vt, n)?;
        vt
    };
    let order = order_by(n, |i| d[i]);
    let values = order.iter().map(|&i| scale.map_or(d[i], |s| d[i] / s)).collect();
    let vectors = if vt.is_empty() { Vec::new() } else { (0..n * n).map(|ij| vt[order[ij % n] * n + ij / n]).collect() };
    Some(Eigh { values, vectors })
}

/// Reduces the Hermitian matrix whose upper triangle `w` holds, row by row, to a real symmetric tridiagonal one, and gives its diagonal, its subdiagonal and each reflection's `τ`. Reflection `j` maps the column below row `j`'s diagonal, the conjugate of the row's items after it, to a real multiple of its first unit vector. Its vector is 1 at column `j + 1`, and `w` keeps the rest of it in row `j`, from column `j + 2`. Each reflection then updates the upper triangle below its row from both sides, as a rank-two update. That update needs `τ B v`, where B is the matrix below and to the right of the reflection's row. One pass over B's rows applies a reflection's update and accumulates the next reflection's `τ B v`. B is then read once for each reflection. `summed_rows` splits each pass's rows across threads.
fn tridiagonal<T: Tiled>(w: &mut [T], n: usize) -> (Vec<T::Real>, Vec<T::Real>, Vec<T>) {
    let zero = T::Real::zero();
    let (mut d, mut e, mut taus) = (vec![zero; n], vec![zero; n], vec![T::zero(); n.saturating_sub(1)]);
    // The previous reflection: its τ, its vector and its τ B v.
    let (mut tau, mut v, mut y) = (T::zero(), vec![T::zero(); n], vec![T::zero(); n]);
    let (mut next_v, mut next_y, mut parts) = (v.clone(), y.clone(), Vec::new());
    for j in 0..n {
        let (m, b) = (n - j, &mut w[j * n..]);
        // B ← B - v uᴴ - u vᴴ, where u = y - (τ/2)(yᴴv) v. B's first row updates first, because the next reflection comes from it.
        if tau != T::zero() {
            let alpha = -(tau * dotc(&y[..m], &v[..m])).div_real(T::Real::one() + T::Real::one());
            axpy(&mut y[..m], alpha, &v[..m]);
            axpyc(&mut b[j..n], -v[0], &y[..m]);
            axpyc(&mut b[j..n], -y[0], &v[..m]);
        }
        d[j] = b[j].re();
        if m == 1 { break; }
        // The reflection maps the column below the diagonal, whose items are the conjugates of the row's.
        let x = &mut b[j + 1..n];
        for z in x.iter_mut() { *z = z.conj() }
        let next = reflector(x);
        (e[j], taus[j]) = (x[0].re(), next);
        next_v[..m - 1].copy_from_slice(x);
        next_v[0] = T::one();
        next_y[..m - 1].fill(T::zero());
        // B's row i + 1 is row i of the next reflection's B.
        summed_rows(&mut b[n..m * n], n, m - 1, &mut next_y[..m - 1], &mut parts, |i, items, sums| {
            let row = &mut items[j + 1 + i..];
            if tau != T::zero() {
                axpyc(row, -v[i + 1], &y[i + 1..m]);
                axpyc(row, -y[i + 1], &v[i + 1..m]);
            }
            if next != T::zero() { symmetric_row(sums, &next_v[..m - 1], row, i) }
        });
        for t in &mut next_y[..m - 1] { *t = next * *t }
        tau = next;
        std::mem::swap(&mut v, &mut next_v);
        std::mem::swap(&mut y, &mut next_y);
    }
    (d, e, taus)
}

/// Adds row `i` of a Hermitian matrix B to `y = B v`, where `row` holds the row's items from the diagonal on. Their conjugates after the diagonal also stand for column `i` below the diagonal.
#[inline(always)]
fn symmetric_row<T: Scalar>(y: &mut [T], v: &[T], row: &[T], i: usize) {
    y[i] = y[i] + dot(row, &v[i..]);
    axpyc(&mut y[i + 1..], v[i], &row[1..]);
}

/// The fewest rows in each piece of a reduction's pass. At 64, values-only SVD and eigen at 1024 ran 1.65 to 2 times faster on 18 threads than as one piece.
const ROW_PIECE: usize = 64;

/// Runs `row(i, items, sums)` on each of rows `0..count` of a reduction's pass, where row `i`'s items are `rows[i * stride..(i + 1) * stride]`, and adds the sums each row gives into `sums`, in pieces of at least `ROW_PIECE` rows that sum into parts of `parts` ([`crate::parallel::summed_of`]).
pub(super) fn summed_rows<T: Tiled, F: Fn(usize, &mut [T], &mut [T]) + Sync>(
    rows: &mut [T], stride: usize, count: usize, sums: &mut [T], parts: &mut Vec<T>, row: F) {
    crate::parallel::summed_of(&mut rows[..count * stride], stride, ROW_PIECE, sums, parts, &|first, rows, sums| {
        for (j, items) in rows.chunks_mut(stride).enumerate() { row(first + j, items, sums) }
    });
}

/// Diagonalises the real symmetric tridiagonal matrix with diagonal `d` and subdiagonal `e` by implicit QL iterations, as EISPACK's `tql2` does. Each rotation also rotates two adjacent rows of `vt`, which starts as Qᵀ and ends as Vᵀ, unless `vt` is empty. `d` ends as the eigenvalues, in no particular order. `None` where an eigenvalue takes more than 30 iterations.
fn implicit_ql<T: Scalar>(d: &mut [T::Real], e: &mut [T::Real], vt: &mut [T], n: usize) -> Option<()> {
    let (zero, one) = (T::Real::zero(), T::Real::one());
    let small = negligible(d.iter().zip(e.iter()).map(|(x, y)| x.abs() + y.abs()));
    for l in 0..n {
        let mut iterations = 0;
        loop {
            // The first negligible subdiagonal item at or after l splits off the block that holds d[l].
            let mut m = l;
            // A matrix holding a NaN runs out of iterations, because `small` is then NaN.
            while m + 1 < n && !(e[m].abs() <= small) { m += 1 }
            if m == l { break; }
            iterations += 1;
            if iterations > 30 { return None; }
            // The Wilkinson shift: the eigenvalue of the leading 2×2 block nearer d[l].
            let g = (d[l + 1] - d[l]) / (e[l] + e[l]);
            let r = plain_hypot(g, one);
            let mut g = d[m] - d[l] + e[l] / (g + if g < zero { -r } else { r });
            let (mut s, mut c, mut p) = (one, one, zero);
            let mut split = false;
            for i in (l..m).rev() {
                let (f, b) = (s * e[i], c * e[i]);
                let r;
                (c, s, r) = givens(g, f);
                e[i + 1] = r;
                if r == zero {
                    // An exact zero splits the block: d[i + 1] has converged.
                    d[i + 1] = d[i + 1] - p;
                    e[m] = zero;
                    split = true;
                    break;
                }
                g = d[i + 1] - p;
                let r = (d[i] - g) * s + (c + c) * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                if !vt.is_empty() {
                    let (x, y) = two_rows(vt, n, i, i + 1);
                    rotate(x, y, c, s);
                }
            }
            if split { continue; }
            d[l] = d[l] - p;
            e[l] = g;
            e[m] = zero;
        }
    }
    Some(())
}

/// The eigen decomposition of the real symmetric tridiagonal matrix with diagonal `d` and subdiagonal `e`, by Cuppen's divide and conquer with Gu and Eisenstat's eigenvectors, as LAPACK's `dstedc` computes it. `d` ends holding the eigenvalues in ascending order. The rows of the `n`×`n` result are unit eigenvectors for them. Problems of at most `leaf` rows go to implicit QL. A matrix holding NaN or an infinity gives `None`.
fn conquer<R: Native + Tiled<Real = R>>(d: &mut [R], e: &mut [R], leaf: usize) -> Option<Vec<R>> {
    let n = d.len();
    if d.iter().chain(e.iter()).any(|x| !x.is_finite()) { return None; }
    let largest = d.iter().chain(e.iter()).fold(R::zero(), |m, x| m.max(x.abs()));
    if largest == R::zero() { return Some(identity(n)); }
    for x in d.iter_mut().chain(e.iter_mut()) { *x = *x / largest }
    let st = if n <= leaf.max(1) {
        let mut st = identity(n);
        let mut e = [e as &[R], &[R::zero()]].concat();
        implicit_ql::<R>(d, &mut e, &mut st, n)?;
        let order = order_by(n, |i| d[i]);
        d.copy_from_slice(&rows_at(d, 1, &order));
        rows_at(&st, n, &order)
    } else {
        let (n1, two) = (n / 2, R::one() + R::one());
        let (e0, rest) = e.split_at_mut(n1 - 1);
        let (rho, e1) = (rest[0], &mut rest[1..]);
        // Tearing ρ out at the split leaves diag(T₀, T₁) + |ρ| w wᵀ, where w is 1 at rows n1 - 1 and n1, signed as ρ there.
        d[n1 - 1] = d[n1 - 1] - rho.abs();
        d[n1] = d[n1] - rho.abs();
        let (d0, d1) = d.split_at_mut(n1);
        let (s0, s1) = (conquer(d0, e0, leaf)?, conquer(d1, e1, leaf)?);
        // In the halves' eigenvectors, w/√2 is z: the last components of T₀'s vectors and the first of T₁'s. The update is then 2|ρ| z zᵀ.
        let n2 = n - n1;
        let r = two.sqrt().recip();
        let signed = if rho < R::zero() { -r } else { r };
        let z: Vec<R> = (0..n1).map(|k| s0[k * n1 + n1 - 1] * r).chain((0..n2).map(|k| s1[k * n2] * signed)).collect();
        merge(d, &z, rho.abs() * two, &s0, &s1, n1)
    };
    for x in d.iter_mut() { *x = *x * largest }
    Some(st)
}

/// One eigenvalue or singular value of a merge: a root of the secular equation, by its index among the kept items, or a deflated item, by its position.
pub(super) enum Source { Root(usize), Deflated(usize) }

/// The eigen decomposition of `diag(d) + rho z zᵀ`, turned into the whole tridiagonal matrix's. The first `n1` items of `d` are the first half's eigenvalues, and the rest the second half's, each in ascending order. The rows of `s0` and `s1` hold the halves' unit eigenvectors. Gives the whole matrix's unit eigenvectors as rows, and leaves its eigenvalues in ascending order in `d`.
fn merge<R: Native + Tiled<Real = R>>(d: &mut [R], z: &[R], rho: R, s0: &[R], s1: &[R], n1: usize) -> Vec<R> {
    let (n, zero, one) = (d.len(), R::zero(), R::one());
    let n2 = n - n1;
    // `p` lists the positions of `d` in ascending order of their values.
    let (mut p, mut i, mut j) = (Vec::with_capacity(n), 0, n1);
    while p.len() < n {
        if j == n || (i < n1 && d[i] < d[j]) {
            p.push(i);
            i += 1;
        } else {
            p.push(j);
            j += 1;
        }
    }
    let mut pd: Vec<R> = p.iter().map(|&k| d[k]).collect();
    let mut pz: Vec<R> = p.iter().map(|&k| z[k]).collect();
    let largest = |x: &[R]| x.iter().fold(zero, |m, v| m.max(v.abs()));
    let zmax = largest(&pz);
    let tol = R::narrow(8.0) * R::epsilon() * largest(&pd).max(zmax);
    let mut st = vec![zero; n * n];
    if rho * zmax <= tol {
        // The update is negligible, so the halves' eigenvectors are the whole matrix's.
        for (j, &k) in p.iter().enumerate() {
            if k < n1 { st[j * n..j * n + n1].copy_from_slice(&s0[k * n1..(k + 1) * n1]); }
            else { st[j * n + n1..(j + 1) * n].copy_from_slice(&s1[(k - n1) * n2..(k - n1 + 1) * n2]); }
        }
        d.copy_from_slice(&pd);
        return st;
    }
    // Deflation. A negligible item of z leaves its eigenvalue and vector unchanged. A run of eigenvalues within `tol` of each other shares one eigenspace. A reflection within that space moves the run's part of z into its first item, deflating the others.
    for v in &mut pz { if (rho * *v).abs() <= tol { *v = zero } }
    let mut runs = Vec::new();
    let mut start = 0;
    while start < n {
        let mut end = start + 1;
        while end < n && pd[end] - pd[start] <= tol {
            pd[end] = pd[start];
            end += 1;
        }
        let x = &mut pz[start..end];
        if x.len() > 1 {
            let tau = reflector(x);
            if tau != zero { runs.push((start, tau, x[1..].to_vec())); }
            x[1..].fill(zero);
        }
        start = end;
    }
    let kept: Vec<usize> = (0..n).filter(|&i| pz[i] != zero).collect();
    let (dk, mut zk): (Vec<R>, Vec<R>) = kept.iter().map(|&i| (pd[i], pz[i])).unzip();
    // Each kept item's eigenvalue is a root of the secular equation 1/ρ + Σ zᵢ²/(dᵢ - λ) = 0, between consecutive dᵢ, or above the last.
    let inverse = rho.recip();
    let f = |shift: R, mu: R| dk.iter().zip(&zk).fold(inverse, |s, (&di, &zi)| s + zi * (zi / ((di - shift) - mu)));
    let four = |shift: [R; 4], mu: [R; 4]| {
        let mut s = [inverse; 4];
        for (&di, &zi) in dk.iter().zip(&zk) { for t in 0..4 { s[t] = s[t] + zi * (zi / ((di - shift[t]) - mu[t])) } }
        s
    };
    let norm2 = zk.iter().fold(zero, |s, &v| v.mla::<FUSED>(v, s));
    let roots = secular::roots(f, four, &dk, dk[dk.len() - 1] + rho * norm2);
    let distance = |t: usize, s: usize| roots[s].1 + (roots[s].0 - dk[t]);
    secular::refine(&mut zk, distance, |t, s| distance(t, s) / (dk[s] - dk[t]));
    let mut values: Vec<(R, Source)> = roots.iter().enumerate().map(|(t, &(shift, mu))| (shift + mu, Source::Root(t))).collect();
    values.extend((0..n).filter(|&i| pz[i] == zero).map(|i| (pd[i], Source::Deflated(i))));
    values.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
    // Build each update eigenvector in `p`'s order, then store it in the halves' original order for the products below.
    let max_run = runs.iter().map(|(_, _, t)| t.len() + 1).max().unwrap_or(0);
    let mut rt = vec![zero; n * n];
    crate::parallel::split(&mut rt, n, &|first, rows| {
        let mut seg = filled(max_run, zero);
        let mut reflect_run = |out: &mut [R], start: usize, at: usize, value: R, tau: R, tail: &[R]| {
            let s = &mut seg[..tail.len() + 1];
            s.fill(zero);
            s[at] = value;
            apply_reflector(s, tau, tail);
            for (r, &v) in s.iter().enumerate() { out[p[start + r]] = v }
        };
        for (j, out) in rows.chunks_exact_mut(n).enumerate() {
            match values[first / n + j].1 {
                Source::Deflated(i) => {
                    let run = runs.partition_point(|(s, _, _)| *s <= i).checked_sub(1).map(|k| &runs[k]).filter(|(s, _, t)| i <= *s + t.len());
                    if let Some((start, tau, tail)) = run { reflect_run(out, *start, i - start, one, *tau, tail) } else { out[p[i]] = one }
                }
                Source::Root(t) => {
                    let (shift, mu) = roots[t];
                    let norm = kept.iter().zip(&dk).zip(&zk).fold(zero, |s, ((&i, &di), &zi)| {
                        let v = zi / ((di - shift) - mu);
                        out[p[i]] = v;
                        v.mla::<FUSED>(v, s)
                    }).sqrt();
                    if kept.len() * 2 >= n && norm > zero { for v in out.iter_mut() { *v = *v / norm } }
                    else { for &i in &kept { out[p[i]] = out[p[i]] / norm } }
                    for (start, tau, tail) in &runs { reflect_run(out, *start, 0, out[p[*start]], *tau, tail) }
                }
            }
        }
        true
    });
    for (x, &(value, _)) in d.iter_mut().zip(&values) { *x = value }
    // The whole matrix's eigenvectors: `rt` times diag(S₀ᵀ, S₁ᵀ).
    let rt = Matrix::rows(&rt, n);
    R::gemm(&mut st, n, rt, Matrix::rows(s0, n1), [n, n1, n1], one, zero);
    R::gemm(&mut st[n1..], n, rt.offset(0, n1), Matrix::rows(s1, n2), [n, n2, n2], one, zero);
    st
}
