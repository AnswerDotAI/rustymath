use super::*;

pub(super) fn map_integer<K, I, const N: usize>(
    object: &K, variant: crate::domain::Variant, inputs: Inputs<'_, '_>, range: std::ops::Range<usize>, judge: crate::domain::Variant,
    output: &mut Output<'_, '_>) -> Result<(), Error> where K: crate::facts::Formula<N>, I: crate::recipe::Overflowing + OutputItem {
    if const { N == 2 } && std::any::TypeId::of::<K>() == std::any::TypeId::of::<crate::Multiply>() {
        for (mask, items) in [(inputs.0[0], inputs.0[1]), (inputs.0[1], inputs.0[0])] {
            if let (Ok(Some(m)), Ok(Some(x))) = (mask.borrowed::<bool>(range.clone(), true), items.borrowed::<I>(range.clone(), variant.checked)) {
                return output
                    .write(range.len(), &|part, slots, _| slots.pairs(m.part(part.start, part.len()), x.part(part.start, part.len()), part.len(), mask_item));
            }
        }
    }
    let ops = crate::recipe::IntegerOps::<I>::new(variant);
    let value = |x| object.integer(&ops, x).unwrap_or(I::FILL);
    if const { K::BOOLEAN } {
        return map_values::<I, bool, N>(
            inputs, range, variant.checked, judge.checked, output, |x| Into::<i64>::into(value(x)) != 0,
            |x, r| verdict(object, judge, &ops, x, I::low(i64::from(r))));
    }
    map_values::<I, I, N>(inputs, range, variant.checked, judge.checked, output, value, |x, r| verdict(object, judge, &ops, x, r))
}

#[inline(always)]
fn mask_item<I: crate::recipe::Overflowing>(m: bool, x: I) -> (I, bool) { (I::low(Into::<i64>::into(x) & i64::from(0i8.wrapping_sub(i8::from(m)))), true) }
