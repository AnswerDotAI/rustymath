use super::*;
use crate::gather::{Same, combine, scatter};

/// Writes into a root of `shape` at `ids`, replacing or combining with the current items. Invalid positions, including fills, write nothing; repeated positions combine with the earlier result.
pub fn at(
    kernel: Option<&Kernel>, root: WriteRoot<'_>, shape: &[usize], values: crate::agreement::Read<'_>, ids: Writes<'_>, checked: bool, settings: Settings,
    output: &mut Buffer) -> Result<(), Error> {
    let (wanted, n) = (output.dtype(), ids.len());
    if values.plan.len() != 1 && values.plan.len() != n { return Err(Error::new(Kind::Length, "write values do not match positions")); }
    let projection = kernel.map_or(Projection::AsIs, |k| k.projection(settings));
    match kernel {
        None => {
            root.initialize(wanted, checked, Projection::AsIs, output)?;
            with_dtype!(wanted, T => at_typed::<T, T>(values, ids, checked, &mut |out, offsets, items| {
                match items { Arg::One(x) => scatter(out, offsets, &[x], Same), Arg::Many(xs) => scatter(out, offsets, xs, Same) }
                None
            }, items_of(output)))?;
        }
        Some(kernel) => kernel.projected(&[values], None, Seed::Identity, settings, |inputs, _| {
            kernel.write(root, shape, inputs[0], ids, checked, projection, settings, output)
        })?,
    }
    finish(output, wanted, crate::domain::Variant { checked, ..crate::domain::Variant::checked(wanted) })
}

/// Gives `write` the offsets of the writes at `ids` a chunk at a time, with their `values` read as `S` and `out` to write them into. It stops at a failure that `write` returns. `write` is one `dyn` call for each chunk, so the traversal compiles once for each pair of types.
pub(super) fn at_typed<S: crate::buffer::Cast, D>(
    values: crate::agreement::Read<'_>, ids: Writes<'_>, checked: bool, write: &mut dyn FnMut(&mut [D], &[usize], Arg<'_, S>) -> Option<Kind>, out: &mut [D]
) -> Result<(), Error> {
    let mut scratch = Vec::new();
    let mut result = Ok(());
    ids.runs_while(&mut |start, offsets| {
        result = (|| {
            for (k, offsets) in offsets.chunks(crate::CHUNK).enumerate() {
                let start = start + k * crate::CHUNK;
                let source = values.part::<S>(if values.plan.len() == 1 { 0..1 } else { start..start + offsets.len() }, checked, &mut scratch)?;
                if let Some(kind) = write(out, offsets, source) { return Err(Error::new(kind, "modified write is outside the function's domain")); }
            }
            Ok(())
        })();
        result.is_ok()
    });
    result
}

/// The items of `output`, which already has its working type.
pub(super) fn items_of<T: crate::buffer::Cast>(output: &mut Buffer) -> &mut [T] { T::vec_mut(output).expect("write output has its working dtype") }

/// Whether at least a third of the first of `offsets` repeat one of the two before them.
fn repeats(offsets: &[usize]) -> bool {
    let first = &offsets[..offsets.len().min(64)];
    first.windows(3).filter(|w| w[2] == w[1] || w[2] == w[0]).count() * 3 >= first.len()
}

/// Combines `values` into `output`'s totals at `ids` by `fold`. Each step into a repeated target waits on the last through memory. So runs of writes that often repeat a target (`repeats`) combine into four partial results for each target, which cuts that wait to about a third, and merge at the end. That needs partial results that fit a 32 KB L1 cache, and at least 8 writes for each total to repay the merge. A checked fold of integers fails where any partial result overflows, even if its total fits. Folds that wrap never fail.
fn reduced(
    fold: crate::reduce::Reduce, variant: crate::domain::Variant, values: crate::agreement::Read<'_>, ids: Writes<'_>, checked: bool, output: &mut Buffer
) -> Result<(), Error> {
    use crate::reduce::Reduction;
    const COLUMNS: usize = 4;
    // Values that total as wider floats convert a chunk at a time, which vectorizes. Narrow integers and Booleans widen in the loop at no cost.
    let variant = match fold.total_dtype(variant) { Some(dtype @ DType::Float(_)) => crate::domain::Variant { dtype, ..variant }, _ => variant };
    native_reduction!(fold, variant.dtype, variant.fails_on_overflow(), |R, T| Some({
        type S = <R as Reduction<T>>::Total;
        let result = |(value, ok): (S, bool)| (value, (!ok && variant.fails_on_overflow()).then_some(Kind::Overflow));
        let step = |total, item| result(<R as Reduction<T>>::checked(total, item));
        let (out, mut parts) = (items_of::<S>(output), Vec::new());
        let splits = size_of_val(out) * COLUMNS <= 1 << 15 && ids.len() >= out.len() * 8;
        at_typed::<T, S>(
            values, ids, checked, &mut |out, offsets, items| {
                if splits && repeats(offsets) {
                    if parts.is_empty() {
                        parts.resize(out.len(), [<R as Reduction<T>>::identity(); COLUMNS]);
                    }
                    combine(&mut parts, offsets, items, step)
                } else {
                    combine(out.as_chunks_mut::<1>().0, offsets, items, step)
                }
            }, out,
        )?;
        for (total, parts) in out.iter_mut().zip(parts) {
            for part in parts {
                let (value, failed) = result(<R as Reduction<T>>::merge(*total, part));
                if let Some(kind) = failed {
                    return Err(Error::new(kind, "modified write is outside the function's domain"));
                }
                *total = value;
            }
        }
        Ok(())
    })).unwrap_or_else(|| Err(Error::new(Kind::Domain, "reduction does not support this dtype")))
}

impl Kernel {
    /// The fold by this kernel's reduction of the `values` in each of `count` groups, where `groups` holds each value's group, which the caller has checked lies from 0 to `count - 1`: a scatter into the reduction's folds of no items, which an empty group keeps. `output` takes the type of the kernel's folds (`Kernel::fold_dtype`). `None` for a kernel with no reduction.
    pub fn fold_groups(
        &self, values: crate::agreement::Read<'_>, groups: crate::buffer::Ints<'_>, count: usize, settings: Settings, output: &mut Buffer
    ) -> Option<Result<(), Error>> {
        let (fold, variant) = (self.fold()?, self.fold_variant(&Seed::Identity));
        if values.plan.len() != groups.len() { return Some(Err(Error::new(Kind::Length, "each value needs a group"))); }
        *output = fold.units(variant, count)?;
        let dtype = self.fold_dtype(self.variant.dtype, groups.len(), None);
        let ids = Writes::Indices { values: View::Integers(groups), size: count };
        Some(
            self.projected(&[values], None, Seed::Identity, settings, |values, _| reduced(fold, variant, values[0], ids, variant.checked, output))
                .and_then(|()| self.folded(output, dtype)))
    }
    /// `values` written into `root`'s items at `ids`, combined by this kernel: by its fold's reduction where that runs at the variant's type or the type the formula computes in (`with_binary_body!`), and otherwise item by item (`Route::At`).
    fn write(
        &self, root: WriteRoot<'_>, shape: &[usize], values: crate::agreement::Read<'_>, ids: Writes<'_>, checked: bool, projection: Projection,
        settings: Settings, output: &mut Buffer) -> Result<(), Error> {
        let variant = self.variant;
        if let Some(fold) = self.fold() {
            if fold == crate::reduce::Reduce::Sum && values.plan.len() == ids.len() && matches!(variant.dtype, DType::Float(FloatWidth::F32 | FloatWidth::F64))
                && let Writes::Walk { base, steps } = ids && let Some(windows) = crate::structure::Walk::new(
                    &crate::gather::Steps::with_base(base, steps.to_vec()), &steps.iter().map(crate::gather::Steps::len).collect::<Vec<_>>(), shape)
                .and_then(|w| w.windows(shape)) {
                    root.initialize(variant.dtype, checked, projection, output)?;
                    return match variant.dtype {
                        DType::Float(FloatWidth::F32) => overlap_added::<f32>(values, &windows, shape, checked, output),
                        DType::Float(FloatWidth::F64) => overlap_added::<f64>(values, &windows, shape, checked, output),
                        _ => unreachable!("overlap-add keeps a real float dtype"),
                    };
                }
            let working = match variant.dtype {
                DType::Boolean => DType::Integer(Width::U8), DType::Float(FloatWidth::F16) => DType::Float(FloatWidth::F32), dtype => dtype
            };
            if let Some(total) = fold.total_dtype(variant) && (total == variant.dtype || total == working) {
                root.initialize(total, checked, projection, output)?;
                return reduced(fold, variant, values, ids, checked, output);
            }
        }
        self.definition.binary(variant, settings, Route::At { root, values, ids, checked, projection }, output)
    }
}

/// Adds consecutive outer frames a chunk at a time. Each chunk collapses its other window axes, then adds straight into its part of the caller's output.
fn overlap_added<T: crate::buffer::Cast + crate::linalg::Scalar>(
    values: crate::agreement::Read<'_>, windows: &[[usize; 3]], shape: &[usize], checked: bool, output: &mut Buffer) -> Result<(), Error> {
    let (mut scratch, mut repeated) = (Vec::new(), Vec::new());
    let [frames, width, step] = windows[0];
    let (frame, inner) = (values.plan.len() / frames, crate::layout::count(&shape[1..]));
    let chunk = (crate::CHUNK / frame).max(1);
    for first in (0..frames).step_by(chunk) {
        let count = chunk.min(frames - first);
        let items = values.part::<T>(first * frame..(first + count) * frame, checked, &mut scratch)?;
        let mut items = match items {
            Arg::One(x) => {
                repeated.clear();
                repeated.resize(count * frame, x);
                std::borrow::Cow::Borrowed(&repeated[..])
            }
            Arg::Many(x) => std::borrow::Cow::Borrowed(x),
        };
        for (a, &[n, w, every]) in windows.iter().enumerate().rev().filter(|&(a, _)| a > 0) {
            let (outer, mid) = windows[..a].iter().enumerate().fold((1, 1), |(o, m), (b, &[n, w, _])| (o * if b == 0 { count } else { n }, m * w));
            items = std::borrow::Cow::Owned(crate::signal::overlap_add(&items, [outer, n, mid, w, crate::layout::count(&shape[a + 1..])], every, shape[a]));
        }
        let len = (count - 1) * step + width;
        let out = T::vec_mut(output).expect("overlap-add keeps its dtype");
        crate::signal::overlap_add_into(&items, [1, count, 1, width, inner], step, len, &mut out[first * step * inner..][..len * inner]);
    }
    Ok(())
}
