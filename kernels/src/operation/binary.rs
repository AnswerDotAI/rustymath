use super::*;

/// A walk that a binary formula runs item by item (`Application::binary`): a fold of `pieces`, or a scan or a walk of adjacent items of `input`, each along the middle axis of `dims`, or a modified write at `ids`.
pub(super) enum Route<'a> {
    Fold { dims: [usize; 3], seed: Seed<'a>, direction: Direction, pieces: &'a Pieces<'a> },
    Scan { dims: [usize; 3], seed: Seed<'a>, direction: Direction, input: crate::agreement::Read<'a> },
    Adjacent { dims: [usize; 3], seed: Option<crate::agreement::Read<'a>>, flip: bool, input: crate::agreement::Read<'a> },
    At { root: WriteRoot<'a>, values: crate::agreement::Read<'a>, ids: Writes<'a>, checked: bool, projection: Projection },
}

pub(super) trait WalkBinary<const N: usize>: crate::facts::Formula<N> {
    /// `route` by this formula's per-item kernels at `variant`'s computing type: `paired` for each row or block, `folded` for each lane of a fold, `chained` for each lane of a scan, and `gather::combine` for each chunk of writes. Everything around them is generic over the item type only.
    fn binary_formula(&self, variant: crate::domain::Variant, settings: Settings, route: Route<'_>, output: &mut Buffer) -> Result<(), Error> {
        if const { N != 2 || Self::MAP_ONLY } { return Err(Error::new(Kind::Length, "an ordered walk needs a binary function")); }
        if variant.dtype == DType::Boolean && let Route::Adjacent { dims, seed, flip, input } = route && let Some(table) = self.truth_table() {
            return adjacent_bool(dims, seed, variant.checked, flip, input, output, table);
        }
        with_binary_body!(self, variant, settings, |T, apply, compare| {
            // `step(total, item)` for every route, swapped for a right walk, so that the routes share one `paired`.
            let step = |right: bool| {
                #[inline(always)]
                move |x, y| if right { apply(y, x) } else { apply(x, y) }
            };
            match route {
                Route::Fold { dims, seed, direction, pieces } => {
                    let step = step(direction == Direction::Right);
                    ordered_fold::<T>(dims, seed, direction, variant.checked, self.identity()[1], pieces, &folded(step), &paired(step), output)
                }
                Route::Scan { dims, seed, direction, input } => {
                    let step = step(direction == Direction::Right);
                    let both = |carry, items: &[T], out: &mut Vec<bool>| compare(carry, items, direction == Direction::Right, out);
                    let (lane, block) = (chained(step), paired(step));
                    let ordered = |items: &[T], dims, seed: Option<&[T]>, out: &mut Vec<T>| {
                        // SAFETY: `paired` initializes every output before reporting an error.
                        unsafe { crate::reduce::ordered_scan(items, dims, seed, out, &lane, &block) }
                            .map_or(Ok(()), |kind| Err(Error::new(kind, "ordered scan is outside the function's domain")))
                    };
                    if const { Self::BOOLEAN } && output.dtype() == DType::Boolean {
                        return crate::reduce::scan_read::<T, T, bool>(dims, seed, direction, variant.checked, input, output, &|items, dims, seed, out| {
                            let zero: T = false.read();
                            if dims[2] == 1 && crate::reduce::comparison_scan(items, dims[1], seed.map(|s| s[0]), step, |x| x != zero, both, out) {
                                return Ok(());
                            }
                            let mut values = Vec::new();
                            ordered(items, dims, seed, &mut values)?;
                            out.extend(values.into_iter().map(|x| x != zero));
                            Ok(())
                        });
                    }
                    crate::reduce::scan_read::<T, T, T>(dims, seed, direction, variant.checked, input, output, &|items, dims, seed, out| {
                        if const { Self::BOOLEAN } && dims[2] == 1 && crate::reduce::comparison_scan(items, dims[1], seed.map(|s| s[0]), step, |x| x, both, out)
                        {
                            return Ok(());
                        }
                        ordered(items, dims, seed, out)
                    })
                }
                Route::Adjacent { dims, seed, flip, input } => {
                    // SAFETY: `paired` initializes every output before reporting an error.
                    unsafe { crate::reduce::adjacent_read::<T>(dims, seed, variant.checked, flip, input, output, &paired(step(false))) }
                }
                Route::At { root, values, ids, checked, projection } => {
                    root.initialize(T::DTYPE, checked, projection, output)?;
                    at_typed::<T, T>(
                        values, ids, checked, &mut |out, offsets, items| crate::gather::combine(out.as_chunks_mut::<1>().0, offsets, items, &apply),
                        items_of(output),
                    )
                }
            }
        })
    }
}
impl<K: crate::facts::Formula<N>, const N: usize> WalkBinary<N> for K {}

fn adjacent_bool(
    dims: [usize; 3], seed: Option<crate::agreement::Read<'_>>, checked: bool, flip: bool, input: crate::agreement::Read<'_>, output: &mut Buffer, table: u8
) -> Result<(), Error> {
    macro_rules! run {
        ($f:expr) => {{
            let block = |a: &[bool], b: &[bool], out: &mut [std::mem::MaybeUninit<bool>]| {
                for ((slot, &x), &y) in out.iter_mut().zip(a).zip(b) {
                    slot.write(($f)(x, y));
                }
                Ok(())
            };
            // SAFETY: `block` writes every slot in `out` (guaranteed equal length to `a` and `b` by `adjacent_read`).
            unsafe { crate::reduce::adjacent_read::<bool>(dims, seed, checked, flip, input, output, &block) }
        }};
    }
    match table {
        6 => run!(|x, y| x ^ y), 8 => run!(|x, y| x & y), 9 => run!(|x, y| x == y), 14 => run!(|x, y| x | y), _ => run!(|x, y| crate::bitwise(table, x, y))
    }
}
