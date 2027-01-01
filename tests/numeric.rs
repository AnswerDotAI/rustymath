pub mod support;

#[cfg(not(target_arch = "wasm32"))]
mod timing {
    /// The nesting rules for shared and exclusive holds, on a lock file of the test's own, which no build or timing holds.
    #[test]
    fn hold_modes_and_lifetimes() {
        use rustymath_timing::hold_at;
        use std::io::ErrorKind::InvalidInput;
        let path = std::env::temp_dir().join(format!("rustymath-timing-{}.lock", std::process::id()));
        let lock = path.to_str().unwrap();
        let first = hold_at(lock, true).unwrap();
        let last = hold_at(lock, true).unwrap();
        drop(first);
        assert_eq!(hold_at(lock, false).err().unwrap().kind(), InvalidInput);
        drop(last);
        let timing = hold_at(lock, false).unwrap();
        for result in [hold_at(lock, true), hold_at(lock, false)] { assert_eq!(result.err().unwrap().kind(), InvalidInput); }
        drop(timing);
        for file in [lock.to_owned(), format!("{lock}.gate")] { std::fs::remove_file(file).unwrap(); }
    }

    /// A budget is the expected cost times its multiplier, rounded up, and a `held` or `busy` line raises one column's budget to the budget for the cost it gives, or to twice a cost marked as an estimate. Only a gap's hold goes stale, once a cost is within 90% of the rule budget.
    #[test]
    fn budgets_follow_the_rule_and_holds() {
        use rustymath_timing as timing;
        assert_eq!([0.2, 0.27, 15.6, 142.0, 12682.0].map(|c| timing::budget("f64", c, false)), [0.5, 0.54, 32.0, 220.0, 17000.0]);
        assert_eq!((timing::budget("f64", 60.0, true), timing::budget("widths", 0.72, false)), (120.0, 0.97));
        let text = "[f64]\n# 2 copies: one read and one write.\n# held linux 15.6: the cause isn't known yet\nExp\t4\t4\n# busy macos 2.7: a busy host\nLog\t4\t4\n# held linux ~60: no run has measured it\nSin\t4\t4\n";
        let cases = timing::cases(text).unwrap();
        let budget = |i: usize, column| timing::Budget::of(cases[i].section, &cases[i].budgets, &cases[i].holds, Some(column)).unwrap();
        assert_eq!(
            [budget(0, 0), budget(0, 1), budget(1, 0), budget(2, 1)].map(|b| b.to_string()), ["4", "32 held from 4", "5.4 busy from 4", "120 held from 4"]
        );
        assert!(budget(0, 1).stale(3.6) && !budget(0, 1).stale(3.7) && !budget(1, 0).stale(1.0));
        for bad in ["# held linux: no cost", "# held linux 15.6", "# held linux 1 linux 2: twice"] {
            assert!(timing::cases(&format!("[f64]\n{bad}\nExp\t4\t4\n")).is_err(), "{bad}");
        }
    }

    /// A `-` budget is no budget in its column. Counts follow the budgets, one field for each measure, and a count fails above its margin times the count recorded, with one more byte for each item for bytes allocated.
    #[test]
    fn counts_follow_budgets() {
        use rustymath_timing::{self as timing, COUNT_MARGIN};
        let cases = timing::cases("[f64]\nExp\t4\t-\tinstructions linux 2.5 macos 2\tallocated linux 0\n").unwrap();
        let case = &cases[0];
        assert_eq!(timing::Budget::of(case.section, &case.budgets, &case.holds, Some(1)), None);
        let instructions = case.count("instructions", Some(1)).unwrap();
        assert!(!instructions.over(3.1, COUNT_MARGIN) && instructions.over(3.2, COUNT_MARGIN) && instructions.over(2.6, 1.0));
        assert!(!case.count("allocated", Some(1)).unwrap().over(1.0, COUNT_MARGIN) && case.count("allocated", Some(0)).is_none());
        for bad in ["Exp\t4\tinstructions linux", "Exp\tinstructions linux 2\t4", "Exp\t4\tinstructions linux 1 linux 2", "Exp\t4\tinstructions mars 2"] {
            assert!(timing::cases(&format!("[f64]\n{bad}\n")).is_err(), "{bad}");
        }
    }
}

mod arith {
    use crate::support::mapped;
    use rustymath::{Abs, Add, Multiply, Sign, Subtract, buffer::Element, domain::Variant, operation::Kernel};

    /// The checked integer kernels of the arithmetic objects at type `$t`, on every pair of edge values, against the exact result in `i128`. Each fails where that doesn't fit `$t`.
    macro_rules! check {
        ($($t:ty),+) => {$({
            let variant = Variant::checked(<$t>::DTYPE);
            let pairs = [Kernel::resolve(Add, variant, [variant.dtype; 2]), Kernel::resolve(Subtract, variant, [variant.dtype; 2]), Kernel::resolve(Multiply, variant, [variant.dtype; 2])].map(Result::unwrap);
            let [abs, sign] = [Kernel::resolve(Abs, variant, [variant.dtype]), Kernel::resolve(Sign, variant, [variant.dtype])].map(Result::unwrap);
            let one = |k: &Kernel, x: $t| mapped(k, [&[x][..]], 1).map(|r: Vec<$t>| r[0]);
            let edges: Vec<$t> = [<$t>::MIN, <$t>::MAX, 0, 1, 2, 3, 7].into_iter().chain([-1i128, -2, -3].map(|v| v as $t))
                .chain([<$t>::MIN / 2, <$t>::MAX / 2, <$t>::MAX - 1, <$t>::MIN.wrapping_add(1)]).collect();
            let fits = |r: i128| <$t>::try_from(r).ok();
            for &x in &edges {
                for &y in &edges {
                    let (a, b) = (x as i128, y as i128);
                    let got = pairs.each_ref().map(|k| mapped(k, [&[x][..], &[y][..]], 1).map(|r: Vec<$t>| r[0]));
                    assert_eq!(got, [fits(a + b), fits(a - b), fits(a * b)], "{x} and {y}");
                }
                assert_eq!(one(&abs, x), fits((x as i128).abs()), "|{x}|");
                assert_eq!(one(&sign, x).map(|s| s as i128), Some((x as i128).signum()), "sign {x}");
            }
        })+};
    }

    #[test]
    fn integer_kernels_match_exact_arithmetic() { check!(u8, i16, i32, i64); }
}

mod convert {
    use half::f16;
    use rustymath::convert::*;

    /// Each conversion against `as` and exact arithmetic, at the edges of each type's range and of the wide limit.
    #[test]
    fn conversions() {
        assert_eq!((int::<i32, f64>(-2147483648.0), int::<i32, f32>(-2147483648.0), int::<i32, f32>(2147483648.0)), (Some(i32::MIN), None, None));
        assert_eq!((int::<u8, f64>(255.0), int::<u8, f64>(256.0), int::<u8, f32>(-1.0), int::<u16, f32>(65535.0)), (Some(255), None, None, Some(65535)));
        assert_eq!((int::<i16, f16>(f16::from_f32(-300.0)), int::<i8, f64>(f64::NAN), int::<i8, f32>(f32::INFINITY)), (Some(-300), None, None));
        assert_eq!((int::<i64, f64>(-2251799813685247.0), int::<i64, f64>(2251799813685248.0)), (Some(-2251799813685247), None));
        assert_eq!((int::<i64, f32>(-1e15), int::<u32, f64>(4294967295.0), int::<u32, f64>(4294967296.0)), (Some(-999999986991104), Some(u32::MAX), None));
        for x in [0.0, -1.0, 2251799813685247.0, -2251799813685247.0, 1e15] { assert_eq!(int::<i64, _>(x), Some(x as i64), "{x}"); }
        for i in [0, 1, -1, 255, 1 << 31, -(1 << 31) - 1, (1 << 53) + 1, (1 << 53) + 3, i64::MAX, i64::MIN, 0x7fff_ffff_ffff_fdff] {
            assert_eq!((float::<f64, i64>(i), float::<f32, i64>(i)), (i as f64, i as f64 as f32), "{i}");
        }
        assert_eq!(
            (float::<f64, u8>(255), float::<f32, u16>(65535), float::<f64, u32>(u32::MAX), float::<f16, i32>(-3)),
            (255.0, 65535.0, 4294967295.0, f16::from_f32(-3.0))
        );
        let mut counts = Vec::<f64>::new();
        count(&mut counts, 0, false, 21);
        count(&mut counts, 20, true, 21);
        assert_eq!(counts, (0..21).chain((0..21).rev()).map(|i| i as f64).collect::<Vec<_>>());
        let mut narrow = Vec::<f32>::new();
        count(&mut narrow, (1 << 24) - 3, false, 8);
        count(&mut narrow, 1 << 31, true, 3);
        let expected = ((1i64 << 24) - 3..(1 << 24) + 5).chain(((1 << 31) - 2..=1 << 31).rev());
        assert_eq!(narrow, expected.map(|i| i as f64 as f32).collect::<Vec<_>>());
    }
}

mod distribution {
    use rustymath::distribution::*;
    use rustymath::{buffer::{Buffer, Element}, domain::Variant, facts::Formula, operation::Kernel};

    fn many<F: Element, K: Formula<1>>(f: K, items: &[F]) -> (bool, Vec<F>) {
        let kernel = Kernel::new(f, Variant::checked(F::DTYPE));
        let mut out = Buffer::with_capacity(kernel.result_dtype(), items.len());
        let ok = rustymath::error::checked(|| crate::support::map(&kernel, [F::view(items)], items.len(), &mut out)).is_ok();
        (ok, F::vec(out).unwrap())
    }

    /// One of each distribution, with each sampling method's case: binomials that draw by inversion, by BTRD and reflected, and Poisson distributions that draw by multiplying and by PTRS. A second Weibull distribution has an odd whole shape, whose root of a negative number is finite, and a density whose power overflows in its upper tail.
    fn cases() -> Vec<Distribution> {
        let d = Distribution::binomial;
        [
            Distribution::normal(1.0, 2.0), Distribution::uniform(-1.0, 3.0), Distribution::beta(0.5, 2.0), Distribution::beta(3.0, 4.0),
            Distribution::cauchy(0.0, 1.0), Distribution::chi_squared(3.0), Distribution::exponential(2.0), Distribution::fisher(4.0, 7.0),
            Distribution::gamma(0.5, 2.0), Distribution::gamma(5.0, 1.0), Distribution::inverse_gamma(3.0, 2.0), Distribution::laplace(1.0, 2.0),
            Distribution::logistic(0.0, 1.0), Distribution::log_normal(0.0, 0.5), Distribution::student_t(3.0), Distribution::weibull(1.5, 2.0),
            Distribution::weibull(199.0, 1.0), d(10, 0.3), d(1000, 0.4), d(100, 0.9), Distribution::poisson(3.0), Distribution::poisson(50.0),
        ].into_iter().map(Result::unwrap).collect()
    }

    #[test]
    fn quantiles_and_pdfs_match_cdfs() {
        for d in cases() {
            for p in [0.001, 0.1, 0.5, 0.9, 0.999] {
                let x = d.quantile(p);
                if d.is_discrete() { assert!(d.cdf(x) >= p * (1.0 - 1e-14) && d.cdf(x - 1.0) < p, "{d:?} at {p}: {x}"); }
                else { assert!((d.cdf(x) - p).abs() < 1e-12, "{d:?} at {p}: cdf({x}) is {}", d.cdf(x)); }
            }
            for p in [0.1, 0.5, 0.9] {
                let x = d.quantile(p);
                if d.is_discrete() {
                    let sum: f64 = (0..=x as u64).map(|k| d.pdf(k as f64)).sum();
                    assert!((sum - d.cdf(x)).abs() < 1e-12, "{d:?} at {x}: masses sum to {sum}, cdf is {}", d.cdf(x));
                } else {
                    let h = 1e-5 * x.abs().max(1e-3);
                    let slope = (d.cdf(x + h) - d.cdf(x - h)) / (2.0 * h);
                    assert!((slope - d.pdf(x)).abs() < 1e-5 * d.pdf(x), "{d:?} at {x}: pdf {} against slope {slope}", d.pdf(x));
                }
            }
        }
    }

    /// The fraction of draws at or below each of three quantiles matches the cdf there, within five standard errors.
    #[test]
    fn samples_follow_cdfs() {
        const N: usize = 20_000;
        let mut rng = super::support::seeded(1);
        let mut out = vec![0.0; N];
        for d in cases() {
            d.samples(&mut rng, &mut out);
            for p in [0.1, 0.5, 0.9] {
                let x = d.quantile(p);
                let c = d.cdf(x);
                let below = out.iter().filter(|&&v| v <= x).count() as f64 / N as f64;
                assert!((below - c).abs() < 5.0 * (c * (1.0 - c) / N as f64).sqrt(), "{d:?}: {below} of draws at most {x}, where the cdf is {c}");
            }
        }
        let mut one = [0.0; 1];
        Distribution::poisson(0.0).unwrap().samples(&mut rng, &mut one);
        assert_eq!(one[0], 0.0);
    }

    /// Each distribution's density and cdf succeed at every x, and its quantile at every p from 0 to 1. A quantile fails at a p outside 0 to 1, where it gives NaN.
    #[test]
    fn domains() {
        let (xs, ps) = ([-1.0, 0.0, 0.25, 0.5, 1.0, 3.0, 100.0, f64::NAN], [0.001, 0.25, 0.5, 0.999]);
        for d in cases() {
            assert!(many(Pdf(d), &xs).0 && many(Cdf(d), &xs).0 && many(Quantile(d), &ps).0, "{d:?}");
            let (ok, out) = many(Quantile(d), &xs);
            assert!(!ok && [0, 5, 6, 7].iter().all(|&i| out[i].is_nan()), "{d:?}");
        }
    }

    /// The worst relative error of `f`'s f32 slice form against `wide`, the same law at f64, over `xs`. The error is relative where the f64 result rounds to a normal f32 number. Elsewhere the f32 result must be a NaN beside a NaN, the same infinity, or at most f32's least normal number in magnitude where the f64 result rounds to zero or a subnormal. A result outside its class, or a success verdict other than the one the f64 results imply, counts as an infinite error.
    fn worst_at_f32(f: impl Formula<1>, wide: impl Fn(f64) -> f64, xs: &[f32]) -> f64 {
        let wants: Vec<f64> = xs.iter().map(|&x| wide(x.into())).collect();
        let (ok, out) = many(f, xs);
        if ok != xs.iter().zip(&wants).all(|(x, w)| !w.is_nan() || x.is_nan()) { return f64::INFINITY; }
        wants.iter().zip(&out).map(|(&want, &r)| {
            let (near, r) = (want as f32, f64::from(r));
            let same = r == f64::from(near) || (r.is_nan() && near.is_nan()) || (near.abs() < f32::MIN_POSITIVE && r.abs() <= f64::from(f32::MIN_POSITIVE));
            if near.is_normal() && !r.is_nan() { ((r - want) / want).abs() } else if same { 0.0 } else { f64::INFINITY }
        }).fold(0.0, f64::max)
    }

    /// The closed-form laws compute in f32 at f32. Their densities, cdfs and quantiles stay within a relative error of 1e-4 of the same laws at f64, in the tails as well as near the centre. The worst cases are quantiles near 0, where `location + scale·l` cancels, and the Weibull density near f32's underflow. At shape 50 the Weibull density's power overflows in f32 where the density is 0, and at shape 0.5 the density at 0 is infinite.
    #[test]
    fn closed_forms_at_f32() {
        let laws = [
            Distribution::uniform(-1.0, 3.0), Distribution::exponential(2.0), Distribution::cauchy(1.0, 2.0), Distribution::laplace(1.0, 2.0),
            Distribution::logistic(1.0, 2.0), Distribution::weibull(1.5, 2.0), Distribution::weibull(50.0, 1.0), Distribution::weibull(0.5, 1.0),
        ].map(Result::unwrap);
        let xs: Vec<f32> = (-960..=960).map(|i| i as f32 / 16.0).chain((0..=24).flat_map(|k| {
            let t = 2f32.powi(k);
            [t, -t]
        })).collect();
        let ps: Vec<f32> = (1..1000).map(|i| i as f32 / 1000.0).chain((1..24).flat_map(|k| {
            let t = 0.5f32.powi(k);
            [t, 1.0 - t]
        })).collect();
        for d in laws {
            let errors = [worst_at_f32(Pdf(d), |x| d.pdf(x), &xs), worst_at_f32(Cdf(d), |x| d.cdf(x), &xs), worst_at_f32(Quantile(d), |p| d.quantile(p), &ps)];
            assert!(errors.iter().all(|&e| e <= 1e-4), "{d:?}: relative errors {errors:?} in the density, cdf and quantile");
        }
    }
}

mod exact {
    use num_rational::BigRational;
    use rustymath::exact::*;

    fn q(n: i64, d: i64) -> BigRational { BigRational::new(n.into(), d.into()) }

    #[test]
    fn exact_functions() -> Result<(), rustymath::error::Error> {
        assert_eq!((residue(&q(3, 1), &q(-7, 1)), residue(&q(1, 2), &q(5, 3)), residue(&q(0, 1), &q(5, 3))), (q(2, 1), q(1, 6), q(5, 3)));
        assert_eq!((gcd(&q(1, 2), &q(1, 3)), gcd(&q(-4, 1), &q(6, 1)), gcd(&q(0, 1), &q(0, 1))), (q(1, 6), q(2, 1), q(0, 1)));
        assert_eq!((lcm(&q(1, 2), &q(1, 3)), lcm(&q(-4, 1), &q(6, 1)), lcm(&q(0, 1), &q(5, 1))), (q(1, 1), q(-12, 1), q(0, 1)));
        // C(5, 2), C(5, 7), C(1/2, 2) = -1/8, C(-1, 2) = 1, C(-3, -5) = (-1)^2 C(4, 2) = 6, C(-3, -1) = 0 and C(1/2, -1) = 0.
        let c: Vec<BigRational> = [(q(5, 1), 2), (q(5, 1), 7), (q(1, 2), 2), (q(-1, 1), 2), (q(-3, 1), -5), (q(-3, 1), -1), (q(1, 2), -1)].iter()
            .map(|(n, k)| binom(n, *k)).collect::<Result<_, _>>()?;
        assert_eq!(c, [q(10, 1), q(0, 1), q(-1, 8), q(1, 1), q(6, 1), q(0, 1), q(0, 1)]);
        Ok(())
    }
}

mod integer {
    use crate::support::{mapped, random};
    use num_bigint::BigInt;
    use rustymath::integer::*;
    use rustymath::{
        Abs, Binom, Pow, buffer::{DType, Element}, domain::Variant, operation::Kernel,
        tolerant::{Ceil, Equal, Floor, FloorDivide, Gcd, Greater, GreaterEqual, Lcm, LessEqual, NotEqual, Residue}
    };

    /// Integers that exercise overflow and sign: the extremes, small numbers, powers of two and random bits.
    fn samples() -> Vec<i64> {
        let mut v = vec![0, 1, -1, 2, -2, 3, -3, 7, -12, 18, i64::MAX, i64::MIN, i64::MAX - 1, i64::MIN + 1, 1 << 32, -(1 << 62)];
        v.extend((0..200).map(|i| random(i) as i64 >> (random(i + 1000) % 64)));
        v
    }

    #[test]
    fn gcd_lcm_power_residue() {
        // Hours, minutes and seconds; a base of 0 that takes what remains; and a quotient that leaves `i64`.
        assert_eq!((encode(&[24, 60, 60], &[3661, 86399]), encode(&[0, 10], &[123])), (Some(vec![1, 1, 1, 23, 59, 59]), Some(vec![12, 3])));
        assert_eq!((encode(&[-1], &[i64::MIN]), decode(&[24, 60, 60], &[1, 1, 1, 23, 59, 59])), (Some(vec![0]), vec![3661, 86399]));
        assert_eq!(encode(&[7, -1], &[i64::MIN, 5]), Some(vec![1, 0, 2, 0]));
        assert_eq!(encode(&[0, -1], &[i64::MIN]), None);
        assert_eq!(decode(&[1, 1 << 62], &[2, 0]), vec![i64::MIN]);
        let fit = |v: i128| i64::try_from(v).ok();
        for &x in &samples() {
            for &y in &samples() {
                let (a, b) = (x as i128, y as i128);
                let g = num_integer::Integer::gcd(&a, &b);
                assert_eq!(gcd(x, y), fit(g), "gcd({x}, {y})");
                assert_eq!(lcm(x, y), if g == 0 { Some(0) } else { fit(a / g * b) }, "lcm({x}, {y})");
                if x == 0 { assert!(residue(0, y) == y && Divisor::new(0).is_none()); continue; }
                // The floored residue, with x's sign, and the quotient it leaves.
                let r = (b % a + a) % a;
                let d = Divisor::new(x).unwrap();
                assert!(residue(x, y) as i128 == r && d.residue(y) as i128 == r, "residue({x}, {y})");
                assert_eq!(d.div_mod(y), fit((b - r) / a).map(|q| (q, r as i64)), "div_mod({x}, {y})");
            }
            for y in -3..70 {
                // A negative y floors 1 ÷ x^-y, and 0 to a negative power gives the greatest i64.
                let want = if y < 0 {
                    Some(if x == 0 { i64::MAX } else { num_integer::Integer::div_floor(&BigInt::from(1), &BigInt::from(x).pow(-y as u32)).try_into().unwrap() })
                } else { BigInt::from(x).pow(y as u32).try_into().ok() };
                assert_eq!(power(x, y), want, "power({x}, {y})");
            }
        }
        assert_eq!([power(0, 0), power(0, -1), power(-1, i64::MIN), power(-2, 63), power(2, 63)], [Some(1), Some(i64::MAX), Some(1), Some(i64::MIN), None]);
    }

    #[test]
    fn binomials() {
        // C(n, k) as the product of n - i for i below k, divided by k!, which holds for every integer n.
        let exact = |n: i64, k: i64| -> Option<i64> {
            let p = (0..k).fold(BigInt::from(1), |p, i| p * (n - i)) / (1..=k).fold(BigInt::from(1), |p, i| p * i);
            p.try_into().ok()
        };
        for n in -40..=70 {
            for k in 0..=75 {
                let c = exact(n, k);
                assert_eq!(binom(n, k), c, "binom({n}, {k})");
                // The float binomial coefficient of whole arguments is exact while the result times |n| + k fits the type's whole numbers.
                let fits = |bits: u32| c.is_some_and(|c| (c.unsigned_abs() as u128) * (n.unsigned_abs() + k as u64) as u128 >> bits == 0);
                if fits(53) { assert_eq!(rustymath::binom(n as f64, k as f64), c.unwrap() as f64, "f64 binom({n}, {k})") }
                if fits(24) { assert_eq!(rustymath::binom(n as f32, k as f32), c.unwrap() as f32, "f32 binom({n}, {k})") }
            }
            assert_eq!(binom(n, -1), Some(i64::from(n == -1)));
        }
        assert_eq!(binom(i64::MIN, 1), Some(i64::MIN));
        assert_eq!(binom(i64::MAX, 1), Some(i64::MAX));
        assert_eq!(binom(i64::MAX, 2), None);
        assert_eq!(binom(-2, 1_000_000_000_000), Some(1_000_000_000_001));
        assert_eq!(binom(-1, i64::MAX), Some(-1));
        for (n, k, c) in [(-2, -3, -2), (-3, -5, 6)] { assert_eq!(binom(n, k), Some(c)); }
        // A whole k with a non-whole n takes the falling factorial, which stays accurate beside the polynomial's roots, where Γ(n + 1)/(Γ(k + 1) Γ(n - k + 1)) cancels: C(n, k) and its slope in n against mpmath, within the documented 2k ulps.
        let near = |got: f64, want: f64, k: f64| assert!((got - want).abs() <= 2.0 * k * f64::EPSILON * want.abs(), "{got} against {want}");
        for (n, k, c, slope) in [
            (0.999999999, 2.0, -4.9999998535903429657e-10, 0.49999999900000002828), (3.000000001, 5.0, -5.0000004178685223475e-11, -0.050000000083333340103),
            (-21.20622351098135, 64.0, 14366238820115916784.0, -20237195289673071829.0), (4.001, 20.0, -1.2883957254018030871e-8, -0.000012868008206733345107),
        ] {
            near(rustymath::binom(n, k), c, k);
            near(rustymath::binom_dn(n, k), slope, k);
        }
        // Other real arguments take the Γ ratio in double words, which keeps C(n, k) within 4 ulps of mpmath for large n, negative arguments and a whole k above 64, and its slope in n where both ψ arguments are from 10 up.
        let close = |got: f64, want: f64| assert!((got - want).abs() <= 4.0 * f64::EPSILON * want.abs(), "{got} against {want}");
        for (n, k, c) in [
            (1.3e16, 2.5, 5.798052885632725e39), (1e36, 1.64, 7.439939859224348e58), (-35.249400585757215, -16.771288022576677, -6.434749405414238e-12),
            (0.8465836218811786, 3.865135317059345, -0.0018154754878552631), (92.57318691468267, 117.0, 1.3012421741507206e-27),
            (7.25, 1.5, 13.909723913795338),
        ] { close(rustymath::binom(n, k), c); }
        for (n, k, slope) in [(1.3e16, 2.5, 1.1150101703139856e24), (1e36, 1.64, 1.220150136912793e23), (92.57318691468267, 117.0, 8.106595581093816e-28)] {
            close(rustymath::binom_dn(n, k), slope);
        }
        // A result the type holds stays finite where a step's product would overflow, in the whole route at f64 and f32, and in the falling factorial and its slopes.
        close(rustymath::binom(1028.0, 514.0), 7.156051054877897e307);
        let c32 = rustymath::binom(130.0f32, 65.0f32);
        assert!((c32 - 9.50676258279607e37).abs() <= 4.0 * f32::EPSILON * 9.50676258279607e37, "{c32}");
        near(rustymath::binom(1_550_000.5, 64.0), 1.1946917951960594e307, 64.0);
        near(rustymath::binom_dn(1_550_000.5, 64.0), 4.933019621902672e302, 64.0);
        near(rustymath::binom_dk(1_550_000.5, 64.0), 1.205091539975857e308, 64.0);
    }

    #[test]
    fn slice_forms() {
        let (xs, ys) = (samples(), samples().into_iter().rev().collect::<Vec<_>>());
        // The integer forms ignore the tolerance.
        let t = rustymath::tolerant::Tolerance::DEFAULT;
        for d in [7, -12, 1, -1, 0, i64::MIN] {
            let out: Vec<i64> = mapped(&Kernel::new(Residue(t), Variant::checked(i64::DTYPE)), [&[d], &ys[..]], ys.len()).unwrap();
            assert_eq!(out, ys.iter().map(|&y| residue(d, y)).collect::<Vec<_>>());
        }
        let ys16: Vec<i16> = (i16::MIN..=i16::MAX).collect();
        for d in [7i16, -12, 1, -1, 0, 3, i16::MAX, i16::MIN] {
            let out: Vec<i16> = mapped(&Kernel::new(Residue(t), Variant::checked(i16::DTYPE)), [&[d], &ys16[..]], ys16.len()).unwrap();
            assert_eq!(out, ys16.iter().map(|&y| residue(d.into(), y.into()) as i16).collect::<Vec<_>>());
        }
        // Every `u8` and `i16` divisor of magnitude 2 or more divides through a 16-bit high product. A quotient too large would show first one below a multiple of the divisor's magnitude, or at 2¹⁵, the largest dividend's magnitude. A quotient too small would show first at a multiple. These dividends therefore test every dividend.
        for d in (i16::MIN..=i16::MAX).filter(|d| d.unsigned_abs() >= 2) {
            let m = i32::from(d.unsigned_abs());
            let ys: Vec<i16> =
                (1..).flat_map(|q| [q * m - 1, q * m]).take_while(|&a| a < 1 << 15).flat_map(|a| [a as i16, -a as i16]).chain([i16::MIN]).collect();
            let out: Vec<i16> = mapped(&Kernel::new(Residue(t), Variant::checked(i16::DTYPE)), [&[d], &ys[..]], ys.len()).unwrap();
            assert_eq!(out, ys.iter().map(|&y| residue(d.into(), y.into()) as i16).collect::<Vec<_>>(), "divisor {d}");
        }
        let ys8: Vec<u8> = (0..=u8::MAX).collect();
        for d in 2..=u8::MAX {
            let out: Vec<u8> = mapped(&Kernel::new(Residue(t), Variant::checked(u8::DTYPE)), [&[d], &ys8[..]], ys8.len()).unwrap();
            assert_eq!(out, ys8.iter().map(|&y| residue(d.into(), y.into()) as u8).collect::<Vec<_>>(), "divisor {d}");
        }
        // Below 2⁵¹ in magnitude, 64-bit dividends take the residue by one divisor through its reciprocal, and every `i32` dividend does. Dividends beside multiples of each divisor, and beside 2⁵¹, test the step that corrects the quotient.
        let limit = (1i64 << 51) - 1;
        for d in [3, -3, 7, -12, 1, -1, 1 << 20, (1 << 50) + 1, -limit] {
            let mut ys: Vec<i64> = samples().into_iter().map(|v| v % limit).chain([limit, -limit, limit - 1, 1 - limit]).collect();
            for k in [1, 2, 3, 1 << 10, 1 << 30, limit / d.abs()] {
                if let Some(m) = k.checked_mul(d) { ys.extend([-1, 0, 1].into_iter().flat_map(|e| [m + e, e - m])); }
            }
            ys.retain(|y| y.abs() <= limit);
            let out: Vec<i64> = mapped(&Kernel::new(Residue(t), Variant::checked(i64::DTYPE)), [&[d], &ys[..]], ys.len()).unwrap();
            assert_eq!(out, ys.iter().map(|&y| residue(d, y)).collect::<Vec<_>>(), "divisor {d}");
        }
        let ys32: Vec<i32> = samples().into_iter().map(|v| v as i32).chain([i32::MIN, i32::MIN + 1, i32::MAX]).collect();
        for d in [3i32, -3, 7, -12, 1, -1, i32::MAX, i32::MIN] {
            let out: Vec<i32> = mapped(&Kernel::new(Residue(t), Variant::checked(i32::DTYPE)), [&[d], &ys32[..]], ys32.len()).unwrap();
            assert_eq!(out, ys32.iter().map(|&y| residue(d.into(), y.into()) as i32).collect::<Vec<_>>(), "divisor {d}");
        }
        let mut out = i64::buffer(vec![5]);
        let gcd_kernel = Kernel::new(Gcd(t), Variant::checked(i64::DTYPE));
        let ok = rustymath::error::checked(|| crate::support::map(&gcd_kernel, [i64::view(&xs), i64::view(&ys)], xs.len(), &mut out)).is_ok();
        assert_eq!(ok, xs.iter().zip(&ys).all(|(&x, &y)| gcd(x, y).is_some()));
        assert_eq!(i64::vec(out).unwrap().len(), xs.len());
        let power = Kernel::new(Pow, Variant::checked(i64::DTYPE));
        assert_eq!(power.integers(&[3, 4]).ok(), Some(81));
        assert!(power.integers(&[3, 40]).is_err());
        assert_eq!(Kernel::new(Binom, Variant::checked(i64::DTYPE)).integers(&[5, 2]).unwrap(), 10);
        assert_eq!(Kernel::new(Lcm(t), Variant::checked(i64::DTYPE)).integers(&[-4, 6]).unwrap(), -12);
        assert!(std::panic::catch_unwind(|| Kernel::new(rustymath::Sin, Variant::checked(i64::DTYPE))).is_err());
    }

    #[test]
    fn other_widths() {
        let t = rustymath::tolerant::Tolerance::DEFAULT;
        // Every pair of `u8`s agrees with the `i64` functions where the result fits, and fails where it doesn't.
        let v = Variant::checked(u8::DTYPE);
        let (gcd_kernel, lcm_kernel, pow_kernel, residue_kernel) =
            (Kernel::new(Gcd(t), v), Kernel::new(Lcm(t), v), Kernel::new(Pow, v), Kernel::new(Residue(t), v));
        for x in 0..=u8::MAX {
            for y in 0..=u8::MAX {
                let (a, b) = (i64::from(x), i64::from(y));
                let fit = |r: Option<i64>| r.and_then(|r| u8::try_from(r).ok());
                assert_eq!(gcd_kernel.integers(&[a, b]).ok().map(|r| r as u8), fit(gcd(a, b)), "gcd({x}, {y})");
                assert_eq!(lcm_kernel.integers(&[a, b]).ok().map(|r| r as u8), fit(lcm(a, b)), "lcm({x}, {y})");
                assert_eq!(pow_kernel.integers(&[a, b]).ok().map(|r| r as u8), fit(power(a, b)), "power({x}, {y})");
                assert_eq!(residue_kernel.integers(&[a, b]).unwrap(), residue(a, b), "residue({x}, {y})");
            }
        }
        // Floor division of every `u8` dividend by every nonzero `u8` divisor, through each width's checked kernel.
        let divide = |dtype| Kernel::resolve(FloorDivide(t), Variant::checked(dtype), [dtype; 2]).unwrap();
        let floor = |x: i64, y: i64| { let q = x / y; if x % y != 0 && (x < 0) != (y < 0) { q - 1 } else { q } };
        let (xs8, ds8): (Vec<u8>, Vec<u8>) = (0..=u8::MAX).flat_map(|x| (1..=u8::MAX).map(move |d| (x, d))).unzip();
        let want: Vec<u8> = xs8.iter().zip(&ds8).map(|(&x, &d)| floor(x.into(), d.into()) as u8).collect();
        assert_eq!(mapped(&divide(u8::DTYPE), [&xs8[..], &ds8[..]], xs8.len()), Some(want));
        // A zero divisor gives `i64`'s limit of the dividend's sign, and 0 for 0 ÷ 0. A narrower width reports that limit as an overflow, so a dynamic call widens to `i64`.
        assert_eq!(mapped(&divide(i64::DTYPE), [&[5i64, -5, 0][..], &[0][..]], 3), Some(vec![i64::MAX, i64::MIN, 0]));
        assert_eq!(mapped(&divide(u8::DTYPE), [&[0u8][..], &[0][..]], 1), Some(vec![0u8]));
        assert_eq!(mapped::<u8, u8, 2>(&divide(u8::DTYPE), [&[5][..], &[0][..]], 1), None);
        // `i16` and `i32` floor division agrees with floor division in `i64` on every `i16` dividend and on `i32` samples beside the type's ends. A quotient past the type fails the whole call.
        let xs16: Vec<i16> = (i16::MIN..=i16::MAX).collect();
        let floor16 = |x: i16, y: i16| i16::try_from(floor(x.into(), y.into())).ok();
        let ds16: Vec<i16> = xs16.iter().map(|&x| x.rotate_left(5) | 1).collect();
        let want: Option<Vec<i16>> = xs16.iter().zip(&ds16).map(|(&x, &d)| floor16(x, d)).collect();
        let divide16 = divide(i16::DTYPE);
        assert_eq!(mapped(&divide16, [&xs16[..], &ds16[..]], xs16.len()), want);
        for d in [7i16, -12, 1, -1, 3, -3, i16::MAX, i16::MIN] {
            for xs in [&xs16[..], &xs16[1..]] {
                let want: Option<Vec<i16>> = xs.iter().map(|&x| floor16(x, d)).collect();
                assert_eq!(mapped(&divide16, [xs, &[d][..]], xs.len()), want, "divisor {d}");
            }
        }
        let xs32: Vec<i32> = samples().into_iter().map(|v| v as i32).chain([i32::MIN, i32::MIN + 1, i32::MAX, i32::MAX - 1]).collect();
        let floor32 = |x: i32, y: i32| i32::try_from(floor(x.into(), y.into())).ok();
        let divide32 = divide(i32::DTYPE);
        for d in [3i32, -3, 7, -12, 1, -1, i32::MAX, i32::MIN, 1 << 16, -(1 << 16) - 1] {
            for xs in [&xs32[..], &xs32[..xs32.len() - 4]] {
                let want: Option<Vec<i32>> = xs.iter().map(|&x| floor32(x, d)).collect();
                assert_eq!(mapped(&divide32, [xs, &[d][..]], xs.len()), want, "divisor {d}");
            }
        }
        // Integers compare exactly, however close they are within the tolerance.
        let (n, m) = (1_000_000_000_000_000i64, 1_000_000_000_000_001i64);
        let (v, ints) = (Variant::checked(i64::DTYPE), [i64::DTYPE; 2]);
        let compare = [
            Kernel::resolve(Equal(t), v, ints), Kernel::resolve(NotEqual(t), v, ints), Kernel::resolve(LessEqual(t), v, ints),
            Kernel::resolve(GreaterEqual(t), v, ints), Kernel::resolve(Greater(t), v, ints),
        ];
        let got = compare.map(|k| mapped(&k.unwrap(), [&[m][..], &[n][..]], 1).map(|r: Vec<bool>| r[0]));
        assert_eq!(got, [false, true, false, true, true].map(Some));
        let [floor, ceil] = [Kernel::resolve(Floor(t), v, [i64::DTYPE]), Kernel::resolve(Ceil(t), v, [i64::DTYPE])].map(Result::unwrap);
        assert_eq!((mapped(&floor, [&[m][..]], 1), mapped(&ceil, [&[-m][..]], 1)), (Some(vec![m]), Some(vec![-m])));
        // `Floor` and `Abs` keep Booleans as they are.
        let booleans = Variant::checked(DType::Boolean);
        for kernel in [Kernel::resolve(Floor(t), booleans, [DType::Boolean]), Kernel::resolve(Abs, booleans, [DType::Boolean])].map(Result::unwrap) {
            assert_eq!(mapped(&kernel, [&[false, true][..]], 2), Some(vec![false, true]));
        }
    }
}

mod number_theory {
    use num_bigint::BigUint;
    use rustymath::error::{Error, Kind};
    use rustymath::number_theory::*;
    use std::cell::Cell;

    const M61: u64 = (1 << 61) - 1;
    const M89: u128 = (1 << 89) - 1;
    const M127: u128 = (1 << 127) - 1;
    /// The largest prime below 2^64.
    const TOP: u64 = u64::MAX - 58;

    #[test]
    fn primality() -> Result<(), Error> {
        let mut primes = Primes::new(0).peekable();
        for n in 0..1u64 << 17 {
            let prime = primes.next_if_eq(&Ok(n)).is_some();
            assert!(is_prime(&n)? == prime && is_prime(&(n as u128))? == prime && is_prime(&BigUint::from(n))? == prime, "{n}");
        }
        assert!(is_prime(&M61)? && is_prime(&TOP)? && is_prime(&M89)? && is_prime(&M127)?);
        assert!(is_prime(&((BigUint::from(1u8) << 521) - 1u8))?);
        // Strong pseudoprimes to every prime base up to 23, 37 and 41.
        assert!(!is_prime(&3825123056546413051u64)?);
        assert!(!is_prime(&318665857834031151167461u128)?);
        assert!(!is_prime(&3317044064679887385961981u128)?);
        assert!(!is_prime(&(BigUint::from(M89) * BigUint::from(M127)))?);
        // Strong Lucas pseudoprimes with Selfridge's parameters, from OEIS A217255.
        for n in [5459u64, 5777, 10877, 16109, 18971, 22499, 24569, 25199, 40309, 58519] { assert!(!is_prime(&n)?, "{n}"); }
        Ok(())
    }

    #[test]
    fn factors() -> Result<(), Error> {
        assert!(factor(&1u64)?.is_empty());
        assert_eq!(factor(&u64::MAX)?, [(3, 1), (5, 1), (17, 1), (257, 1), (641, 1), (65537, 1), (6700417, 1)]);
        assert_eq!(factor(&((1u128 << 64) + 1))?, [(274177, 1), (67280421310721, 1)]);
        assert_eq!(factor(&(((1u128 << 31) - 1) * M61 as u128))?, [((1 << 31) - 1, 1), (M61 as u128, 1)]);
        let big = BigUint::from(1000003u64).pow(2) * 1000033u64 * BigUint::from(M127);
        assert_eq!(factor(&big)?, [(1000003u64.into(), 2), (1000033u64.into(), 1), (M127.into(), 1)]);
        assert_eq!(totient(&36u64)?, 12);
        assert_eq!(totient(&u64::MAX)?, 2 * 4 * 16 * 256 * 640 * 65536 * 6700416);
        Ok(())
    }

    #[test]
    fn neighbours() -> Result<(), Error> {
        assert_eq!([next_prime(&0u64)?, next_prime(&2)?, next_prime(&13)?], [Some(2), Some(3), Some(17)]);
        assert_eq!([prev_prime(&2u64)?, prev_prime(&3)?, prev_prime(&100)?], [None, Some(2), Some(97)]);
        assert_eq!(next_prime(&(u64::MAX - 70))?, Some(TOP));
        assert_eq!(next_prime(&TOP)?, None);
        assert_eq!(next_prime(&(TOP as u128))?, Some((1 << 64) + 13));
        assert_eq!(prev_prime(&(1u128 << 64))?, Some(TOP as u128));
        Ok(())
    }

    #[test]
    fn counting() -> Result<(), Error> {
        let mut n = 1;
        for expected in [4, 25, 168, 1229, 9592, 78498, 664579] {
            n *= 10;
            assert_eq!(prime_count(n)?, expected);
        }
        // Counting and enumeration agree on each side of the first segments' ends.
        let (mut end, mut size) = (0, FIRST as u64);
        for _ in 0..4 {
            end += 30 * size;
            size = (2 * size).min(BYTES as u64);
            for n in [end - 1, end, end + 1] { assert_eq!(prime_count(n)?, Primes::new(0).map(Result::unwrap).take_while(|&p| p < n).count() as u64); }
        }
        assert_eq!([0, 3, 4, 6, 7, 29, 30, 98].map(|n| Primes::new(n).next()), [2, 3, 5, 7, 7, 29, 31, 101].map(|p| Some(Ok(p))));
        assert_eq!(Primes::new(0).nth(999_999), Some(Ok(15_485_863)));
        let mut primes = Primes::new(0);
        assert_eq!([primes.nth(3), primes.nth(0), primes.nth(2)], [7, 11, 19].map(|p| Some(Ok(p))));
        Ok(())
    }

    #[test]
    fn cancellation() {
        thread_local! { static STOP: Cell<bool> = const { Cell::new(false) }; }
        rustymath::interrupt::install(|| if STOP.get() { Err(Error::new(Kind::Interrupt, "stopped")) } else { Ok(()) });
        STOP.set(true);
        assert_eq!(factor(&((1u128 << 64) + 1)).map_err(|e| e.kind), Err(Kind::Interrupt));
        assert_eq!(prime_count(1 << 20).map_err(|e| e.kind), Err(Kind::Interrupt));
        assert_eq!(Primes::new(0).nth(0), Some(Ok(2)));
        STOP.set(false);
    }
}

mod operation {
    use rustymath::{
        agreement::{Agreement, Binding, Mapping, Missing, Read, ReadPlan}, array::{Array, ArrayView}, buffer::{Buffer, DType, Element, Width},
        domain::{Range, Variant}, error::{self, Error, ErrorSlot}, facts::{self, Formula}, gather::Steps, layout::Layout, operation::{Kernel, Settings},
        reduce::{Direction, Seed}
    };

    fn view<'a>(layout: &'a Layout, data: rustymath::buffer::View<'a>, mapping: &Mapping) -> ArrayView<'a> {
        ArrayView::new(layout, vec![Binding::full(data)], ReadPlan::input(0, data.len()).remapped(mapping.clone(), layout.count(), Missing::Default)).unwrap()
    }

    fn apply<const N: usize>(kernel: &Kernel, inputs: [ArrayView<'_>; N]) -> Result<Buffer, Error> {
        let layout = inputs.iter().try_fold(Layout::EMPTY, |l, a| Agreement::new(&l, a.layout()).map(|a| a.layout))?;
        let inputs = inputs.each_ref().map(|a| a.remapped(Agreement::new(&layout, a.layout()).unwrap().right, layout.count()));
        let reads = inputs.each_ref().map(ArrayView::read);
        let mut out = Buffer::with_capacity(kernel.result_dtype(), layout.count());
        kernel.map(&reads, 0..layout.count(), Settings { tolerance: rustymath::tolerant::Tolerance::DEFAULT }, &mut out)?;
        Ok(out)
    }

    #[test]
    fn mapped_kernels_append_direct_converted_and_failed_results() {
        use rustymath::{Add, Sqrt, buffer::{MapOutput, Scratch}, parallel::Slots, tolerant::{Less, Tolerance}};
        fn append(kernel: &Kernel, inputs: &[rustymath::buffer::View<'_>], n: usize, values: &mut Vec<f64>) -> Result<(), Error> {
            let layout = Layout::from([n]);
            let inputs: Vec<_> = inputs.iter().map(|&data| view(&layout, data, &if data.len() == 1 { Mapping::Single } else { Mapping::Linear(1) })).collect();
            let reads: Vec<_> = inputs.iter().map(ArrayView::read).collect();
            let map = rustymath::operation::Map::Kernel(kernel.clone(), Settings { tolerance: Tolerance::EXACT });
            Slots::append(values, n, |slots| map.run(&reads, 0..n, &mut Scratch::default(), MapOutput::F64(slots)))
        }
        fn convert(data: rustymath::buffer::View<'_>, dtype: DType, values: &mut Buffer) -> Result<(), Error> {
            let sources = [Binding::full(data)];
            let plan = ReadPlan::input(0, data.len());
            let map = rustymath::operation::Map::Convert(
                rustymath::convert::Conversion { input: data.dtype(), output: dtype, kind: rustymath::convert::ConversionKind::Cast },
                Settings { tolerance: Tolerance::EXACT }, true);
            map.run(&[Read { sources: &sources, plan: &plan }], 0..data.len(), &mut Scratch::default(), MapOutput::Buffer(values))
        }
        let float = f64::DTYPE;
        let add = Kernel::resolve(Add, Variant::checked(float), [float; 2]).unwrap();
        let row_shape = Layout::from([2, 32]);
        let rows = view(&row_shape, f64::view(&[1., 2.]), &Mapping::Linear(32));
        assert!(add.map(&[rows.read(), rows.read()], 0..65, Settings { tolerance: Tolerance::EXACT }, &mut Buffer::with_capacity(float, 0)).is_err());
        let narrow = [1i16, 2];
        let mixed = view(&row_shape, i16::view(&narrow), &Mapping::Linear(32));
        let ones = [1.; 64];
        let dense = view(&row_shape, f64::view(&ones), &Mapping::Linear(1));
        let out = apply(&add, [mixed, dense.clone()]).unwrap();
        assert_eq!(f64::of(out.view()).unwrap(), &[vec![2.; 32], vec![3.; 32]].concat());
        let complex = [num_complex::Complex64::new(1., 0.), num_complex::Complex64::new(2., 1.)];
        let bad = view(&row_shape, num_complex::Complex64::view(&complex), &Mapping::Linear(32));
        let mut out = Buffer::with_capacity(float, 0);
        assert!(add.map(&[bad.read(), dense.read()], 0..64, Settings { tolerance: Tolerance::EXACT }, &mut out).is_err());
        assert_eq!(out.len(), 64);
        let mut values = vec![10.];
        append(&add, &[f64::view(&[1.]), f64::view(&[2., 3., 4.])], 3, &mut values).unwrap();
        assert_eq!(values, [10., 3., 4., 5.]);
        let less = Kernel::resolve(Less(Tolerance::EXACT), Variant::checked(float), [float; 2]).unwrap();
        append(&less, &[f64::view(&[3.]), f64::view(&[2., 3., 4.])], 3, &mut values).unwrap();
        assert_eq!(values, [10., 3., 4., 5., 0., 0., 1.]);
        let complex = num_complex::Complex64::DTYPE;
        let sqrt = Kernel::resolve(Sqrt, Variant::checked(complex), [complex]).unwrap();
        let result = append(&sqrt, &[num_complex::Complex64::view(&[num_complex::Complex64::new(-1., 0.)])], 1, &mut values);
        assert!(result.is_err());
        assert_eq!(values.len(), 8);
        let ints = Kernel::resolve(Add, Variant::checked(i64::DTYPE), [float; 2]).unwrap();
        let inputs = [f64::view(&[f64::NAN]), f64::view(&[1.])];
        append(&ints, &inputs, 0, &mut values).unwrap();
        assert!(append(&ints, &inputs, 1, &mut values).is_err());
        assert_eq!(values.len(), 9);
        let data = f64::view(&[-1.5, 2.9]);
        assert_eq!(i16::vec(Buffer::floored(data, i16::DTYPE, Tolerance::EXACT).unwrap()).unwrap(), [-2, 2]);
        assert_eq!(i16::vec(Buffer::cast_results(data, i16::DTYPE, true).unwrap()).unwrap(), [-1, 2]);
        assert_eq!(u8::vec(Buffer::floored(i64::view(&[300]), u8::DTYPE, Tolerance::EXACT).unwrap()).unwrap(), [44]);
        let precise = f64::view(&[1. + f64::EPSILON, 2.5]);
        let mut narrow = f32::buffer(vec![9.]);
        convert(precise, f32::DTYPE, &mut narrow).unwrap();
        assert_eq!(f32::of(narrow.view()).unwrap(), [9., 1., 2.5]);
        let mut wide = f64::buffer(vec![9.]);
        convert(precise, f32::DTYPE, &mut wide).unwrap();
        assert_eq!(f64::of(wide.view()).unwrap(), [9., 1., 2.5]);
        let errors = rustymath::error::ErrorSlot::default();
        errors.within(|| {
            assert!(Buffer::kept(data, i16::DTYPE).is_ok());
            assert_eq!(errors.take().unwrap().kind, rustymath::error::Kind::Domain);
            assert!(Buffer::cast_results(i64::view(&[300]), u8::DTYPE, true).is_ok());
            assert_eq!(errors.take().unwrap().kind, rustymath::error::Kind::Overflow);
            assert!(Buffer::cast_results(i64::view(&[0xd800]), char::DTYPE, true).is_ok());
            assert_eq!(errors.take().unwrap().kind, rustymath::error::Kind::Domain);
            let mut partial = f64::buffer(vec![9.]);
            let complex = [num_complex::Complex64::new(1., 0.), num_complex::Complex64::new(2., 1.)];
            assert!(convert(num_complex::Complex64::view(&complex), float, &mut partial).is_ok());
            assert_eq!((partial.len(), f64::of(partial.view()).unwrap()[0]), (3, 9.));
            assert_eq!(errors.take().unwrap().kind, rustymath::error::Kind::Domain);
        });
    }

    /// A kernel admits the errors that its arguments can raise: an integer overflow from a zero divisor, and a NaN from outside a function's domain, though the range of its results there is one number.
    #[test]
    fn kernels_admit_the_errors_that_their_arguments_can_raise() {
        use rustymath::{buffer::FloatWidth, facts::Op};
        let (int, float) = (DType::Integer(Width::I32), DType::Float(FloatWidth::F64));
        for (op, dtype, lo, hi) in [(Op::Reciprocal, int, 0., 9.), (Op::Sqrt, float, -4., 0.), (Op::Ln, float, -4., -1.), (Op::Acos, float, 1., 2.)] {
            let kernel = Kernel::of(op, Variant::checked(dtype), &[dtype]).unwrap().unwrap();
            assert!(kernel.may_raise_on(&[Range { lo, hi }]), "{op:?}");
        }
    }

    #[test]
    fn native_operations_use_input_kinds_and_run_settings() {
        use rustymath::{Add, Binom, Bitwise, Exp, Subtract, tolerant::{Residue, Tolerance}};
        let (small, wide) = (DType::Integer(Width::I16), DType::Integer(Width::I64));
        let exp = Kernel::resolve(Exp, Variant::checked(wide), [wide]).unwrap();
        let mut out = Buffer::with_capacity(exp.result_dtype(), 2);
        crate::support::map(&exp, [i64::view(&[0, 1])], 2, &mut out).unwrap();
        let r = f64::vec(out).unwrap();
        assert!(r[0] == 1. && (r[1] - std::f64::consts::E).abs() < 1e-15);
        let add = Kernel::resolve(Add, Variant::checked(DType::Boolean), [DType::Boolean; 2]).unwrap();
        let mut out = Buffer::with_capacity(add.result_dtype(), 3);
        crate::support::map(&add, [bool::view(&[true]), bool::view(&[true, false, true])], 3, &mut out).unwrap();
        assert_eq!(i64::vec(out).unwrap(), [2, 1, 2]);
        let byte = Kernel::resolve(Add, Variant::checked(u8::DTYPE), [u8::DTYPE; 2]).unwrap();
        assert!(byte.range_on(&[Range::of(Some(200.)); 2], false).hi >= 400.);
        let checked = Kernel::resolve(Add, Variant::checked(wide), [wide; 2]).unwrap();
        let slot = ErrorSlot::new();
        let mut out = Buffer::with_capacity(wide, 1);
        slot.within(|| crate::support::map(&checked, [i64::view(&[i64::MAX]), i64::view(&[1])], 1, &mut out)).unwrap();
        assert!(slot.pending());
        let wrapped = Kernel::resolve(Add, Variant { wrapping: true, ..Variant::checked(wide) }, [wide; 2]).unwrap();
        let mut out = Buffer::with_capacity(wide, 1);
        error::checked(|| crate::support::map(&wrapped, [i64::view(&[i64::MAX]), i64::view(&[1])], 1, &mut out)).unwrap();
        assert_eq!(i64::vec(out).unwrap(), [i64::MIN]);
        let range = wrapped.range_on(&[Range::of(Some(i64::MAX as f64)), Range::of(Some(1.))], false);
        assert!(Range::of(Some(i64::MIN as f64)).within(range.lo, range.hi));
        let binom = Kernel::resolve(Binom, Variant { wrapping: true, ..Variant::checked(wide) }, [wide; 2]).unwrap();
        let mut out = Buffer::with_capacity(wide, 3);
        error::checked(|| crate::support::map(&binom, [i64::view(&[200, -200, 67]), i64::view(&[100, 101, 33])], 3, &mut out)).unwrap();
        assert_eq!(i64::vec(out).unwrap(), [3674307795577560168, -7960601317545944800, -4220223336089263246]);
        let input = [Binding::full(i16::view(&[10, 2, 3]))];
        let plan = ReadPlan::input(0, 3);
        let read = Read { sources: &input, plan: &plan };
        let subtract = Kernel::resolve(Subtract, Variant::checked(small), [small; 2]).unwrap();
        let mut out = Buffer::with_capacity(small, 3);
        subtract.scan([1, 3, 1], Seed::Identity, Direction::Left, Settings { tolerance: rustymath::tolerant::Tolerance::DEFAULT }, read, &mut out).unwrap();
        assert_eq!(i16::vec(out).unwrap(), [10, 8, 5]);
        let (matrix, row) = (Layout::from([3, 2]), Layout::from([2]));
        let values = ArrayView::compact(&matrix, i16::view(&[1, 2, 3, 4, 5, 6]));
        let starts = ArrayView::compact(&row, i16::view(&[100, 200]));
        for (seed, expected) in [(Seed::Identity, [1, 2, -2, -2, -7, -8]), (Seed::Initial(starts.read()), [99, 198, 96, 194, 91, 188])] {
            let mut out = Buffer::with_capacity(small, 6);
            subtract.scan([1, 3, 2], seed, Direction::Left, Settings { tolerance: Tolerance::EXACT }, values.read(), &mut out).unwrap();
            assert_eq!(i16::vec(out).unwrap(), expected);
        }
        let seed = [Binding::full(i64::view(&[100]))];
        let scalar = ReadPlan::input(0, 1);
        let seed = Read { sources: &seed, plan: &scalar };
        let mut out = Buffer::with_capacity(small, 1);
        subtract.fold_read(&[3], Some(0), Seed::Tail(seed), Direction::Right, Settings { tolerance: rustymath::tolerant::Tolerance::DEFAULT }, read, &mut out)
            .unwrap();
        assert_eq!(i16::vec(out).unwrap(), [-89]);
        let dtype = f64::DTYPE;
        let residue = Kernel::resolve(Residue(Tolerance::EXACT), Variant::checked(dtype), [dtype; 2]).unwrap();
        let values = [[3.], [3. - 1e-14]];
        let bindings = values.each_ref().map(|x| Binding::full(f64::view(x)));
        let reads = bindings.each_ref().map(|x| Read { sources: std::slice::from_ref(x), plan: &scalar });
        assert_ne!(facts::formula_at(&Residue(Tolerance::EXACT), [3., values[1][0]]), facts::formula_at(&Residue(Tolerance::DEFAULT), [3., values[1][0]]));
        for tolerance in [Tolerance::EXACT, Tolerance::DEFAULT] {
            let mut out = Buffer::with_capacity(dtype, 1);
            residue.map(&reads, 0..1, Settings { tolerance }, &mut out).unwrap();
            assert_eq!(f64::vec(out).unwrap(), [facts::formula_at(&Residue(tolerance), [3., values[1][0]])]);
        }
        for table in 0..16 {
            let kernel = Kernel::resolve(Bitwise(table), Variant::checked(DType::Boolean), [DType::Boolean; 2]).unwrap();
            let mut out = Buffer::with_capacity(DType::Boolean, 4);
            crate::support::map(&kernel, [bool::view(&[false, false, true, true]), bool::view(&[false, true, false, true])], 4, &mut out).unwrap();
            let bits: Vec<bool> = (0..4).map(|i| table >> i & 1 != 0).collect();
            assert_eq!(bool::vec(out).unwrap(), bits);
            let any = Range::of_dtype(DType::Boolean);
            for same in [false, true] {
                let got = kernel.range_on(&[any, any], same);
                let active: Vec<f64> = bits.iter().enumerate().filter(|(i, _)| !same || *i == 0 || *i == 3).map(|(_, &b)| u8::from(b) as f64).collect();
                assert_eq!(got, Range { lo: active.iter().copied().fold(1., f64::min), hi: active.iter().copied().fold(0., f64::max) });
            }
            let unary = Kernel::resolve(Bitwise(table), Variant::checked(DType::Boolean), [DType::Boolean]).unwrap();
            assert!(unary.fold().is_none());
            let (u0, u1) = (u8::from(bits[0]) as f64, u8::from(bits[1]) as f64);
            assert_eq!(unary.range_on(&[any], false), Range { lo: u0.min(u1), hi: u0.max(u1) });
            for (xr, yr) in [(-5i64..=-1, -4i64..=-2), (-3..=4, -2..=5), (0..=7, 0..=11)] {
                let bound =
                    Bitwise(table).range([Range { lo: *xr.start() as f64, hi: *xr.end() as f64 }, Range { lo: *yr.start() as f64, hi: *yr.end() as f64 }]);
                for x in xr.clone() { for y in yr.clone() { assert!(Range::of(Some(rustymath::bitwise(table, x, y) as f64)).within(bound.lo, bound.hi)); } }
            }
            let r16 = Kernel::resolve(Bitwise(table), Variant::checked(small), [small; 2]).unwrap().range_on(&[Range::of_dtype(small); 2], false);
            assert!(r16.within(i16::MIN as f64, i16::MAX as f64));
        }
        let (a16, b16) = ([0i16, 1, -1, 0x5555, i16::MIN], [0i16, 3, 0x0f0f, -0x5556, i16::MAX]);
        for table in [6, 8, 14] {
            let k = Kernel::resolve(Bitwise(table), Variant::checked(small), [small; 2]).unwrap();
            let mut out = Buffer::with_capacity(small, a16.len());
            crate::support::map(&k, [i16::view(&a16), i16::view(&b16)], a16.len(), &mut out).unwrap();
            assert_eq!(i16::vec(out).unwrap(), a16.iter().zip(b16).map(|(&x, y)| rustymath::bitwise(table, x, y)).collect::<Vec<_>>());
        }
        assert_eq!(wrapped.range_on(&[Range { lo: 0., hi: 1000. }; 2], false), Range { lo: 0., hi: 2000. });
        assert_eq!(wrapped.range_on(&[Range::of(Some(((1i64 << 53) - 1) as f64)), Range::of(Some(2.))], false), Range::of_dtype(wide));
        assert_eq!(Bitwise(3).range([Range::of(Some((1i64 << 53) as f64)); 2]), Range::ANY);
        let min_bc = Kernel::resolve(rustymath::reduce::Minimum, Variant::checked(DType::Boolean), [DType::Boolean, DType::Character]).unwrap();
        assert_eq!(min_bc.range_on(&[Range::of(Some(1.)), Range::of(Some(65.))], false), Range::of(Some(1.)));
        let mask = [false, true, true, false, true];
        let vals = [0i64, i64::MIN, -7, 42, i64::MAX];
        let mul = Kernel::resolve(rustymath::Multiply, Variant { wrapping: true, ..Variant::checked(wide) }, [DType::Boolean, wide]).unwrap();
        let want: Vec<i64> = mask.iter().zip(vals).map(|(&m, x)| if m { x } else { 0 }).collect();
        for swap in [false, true] {
            let mut out = Buffer::with_capacity(wide, vals.len());
            let args = if swap { [i64::view(&vals), bool::view(&mask)] } else { [bool::view(&mask), i64::view(&vals)] };
            crate::support::map(&mul, args, vals.len(), &mut out).unwrap();
            assert_eq!(i64::vec(out).unwrap(), want);
        }
        let five = Layout::from([5]);
        let rev = view(&five, bool::view(&mask), &Mapping::from(vec![Steps::Stride { start: 4, len: 5, step: -1 }]));
        assert_eq!(i64::vec(apply(&mul, [rev, ArrayView::compact(&five, i64::view(&vals))]).unwrap()).unwrap(), [0, 0, -7, 42, 0]);
        for (op, table) in [
            (rustymath::facts::Op::NotEqual(Tolerance::EXACT), 6u8), (rustymath::facts::Op::Equal(Tolerance::EXACT), 9),
            (rustymath::facts::Op::Less(Tolerance::EXACT), 2),
        ] {
            let k = Kernel::of(op, Variant::checked(DType::Boolean), &[DType::Boolean; 2]).unwrap().unwrap();
            let bits: Vec<bool> = (0..19).map(|i| (i * 5 + 1) % 3 == 0).collect();
            for len in [0, 1, 19] {
                let src = [Binding::full(bool::view(&bits[..len]))];
                let plan = ReadPlan::input(0, len);
                let s = [Binding::full(bool::view(&[true]))];
                for (seeded, flip) in [(false, false), (true, false), (true, true)] {
                    let mut out = Buffer::with_capacity(DType::Boolean, len);
                    let seed = seeded.then_some(Read { sources: &s, plan: &scalar });
                    k.adjacent([1, len, 1], seed, flip, Settings { tolerance: Tolerance::EXACT }, Read { sources: &src, plan: &plan }, &mut out).unwrap();
                    let expected: Vec<bool> = (0..len).map(|i| {
                        let prev = if i == 0 { if seeded { Some(true) } else { None } } else { Some(bits[i - 1]) };
                        prev.map_or(bits[i], |p| if flip { rustymath::bitwise(table, bits[i], p) } else { rustymath::bitwise(table, p, bits[i]) })
                    }).collect();
                    assert_eq!(bool::vec(out).unwrap(), expected);
                }
            }
        }
    }

    #[test]
    fn inverse_folds_keep_logical_order() {
        use rustymath::{Divide, MathishDivide, Subtract, reduce::{Piece, Total}};
        let dtype = DType::Float(rustymath::buffer::FloatWidth::F64);
        let subtract = Kernel::resolve(Subtract, Variant::checked(dtype), [dtype; 2]).unwrap();
        let divide = Kernel::resolve(Divide, Variant::checked(dtype), [dtype; 2]).unwrap();
        let mathish = Kernel::resolve(MathishDivide, Variant::checked(dtype), [dtype; 2]).unwrap();
        let fold = |kernel: &Kernel, shape: &[usize], axis, mapping: Mapping, data: &Buffer| {
            let layout = Layout::from(shape.to_vec());
            let input = view(&layout, data.view(), &mapping);
            let mut out = Buffer::with_capacity(kernel.fold_dtype(data.dtype(), shape[axis], None), 0);
            let order = kernel.fold_read(
                    shape, Some(axis), Seed::Identity, Direction::Right, Settings { tolerance: rustymath::tolerant::Tolerance::DEFAULT }, input.read(), &mut out
                ).unwrap();
            out.ordered(order)
        };
        let mut data = vec![0.; 128];
        data[2] = 1.;
        let data = f64::buffer(data);
        assert_eq!(f64::vec(fold(&subtract, &[64, 2], 0, Mapping::Linear(1), &data)).unwrap(), [-1., 0.]);
        let transpose = Mapping::from(vec![Steps::along(2, 1), Steps::along(64, 2)]);
        assert_eq!(f64::vec(fold(&subtract, &[2, 64], 1, transpose, &data)).unwrap(), [-1., 0.]);
        let reverse = Mapping::from(vec![Steps::Stride { start: 1, len: 2, step: -1 }]);
        assert_eq!(f64::vec(fold(&subtract, &[2], 0, reverse, &f64::buffer(vec![1., 2.]))).unwrap(), [1.]);
        let windows = Mapping::from(vec![Steps::along(2, 1), Steps::along(3, 1)]);
        assert_eq!(f64::vec(fold(&subtract, &[2, 3], 1, windows, &f64::buffer(vec![1., 2., 3., 4.]))).unwrap(), [2., 3.]);
        let add = Kernel::resolve(rustymath::Add, Variant::checked(dtype), [dtype; 2]).unwrap();
        let windows = Mapping::from(vec![Steps::along(2, 6), Steps::along(4, 1), Steps::along(3, 6), Steps::along(3, 1)]);
        let data = f64::buffer((0..24).map(|n| 0.5 * f64::from(n)).collect());
        let rows = fold(&add, &[2, 4, 3, 3], 3, windows, &data);
        assert_eq!(rows.len(), 24);
        let sums = fold(&add, &[2, 4, 3], 2, Mapping::Linear(1), &rows);
        assert_eq!(f64::vec(sums).unwrap(), [31.5, 36., 40.5, 45., 58.5, 63., 67.5, 72.]);
        for (kernel, values, expected) in [(&divide, vec![8., 2., 2.], 8.), (&mathish, vec![0., 0.], 0.), (&subtract, vec![], 0.), (&divide, vec![], 1.)] {
            assert_eq!(f64::vec(fold(kernel, &[values.len()], 0, Mapping::Linear(1), &f64::buffer(values))).unwrap(), [expected]);
        }
        let values = [1., 2., 3., 4., 5., 6.];
        let pieces = |range: std::ops::Range<usize>, emit: &mut dyn FnMut(usize, Piece<'_>)| {
            for at in (range.start..range.end).step_by(3) { emit(at, Piece::Items(f64::view(&values[at..(at + 3).min(range.end)]))); }
            Ok(())
        };
        let mut out = Buffer::with_capacity(dtype, 1);
        subtract.fold_pieces([1, 6, 1], Seed::Identity, Direction::Right, Settings { tolerance: rustymath::tolerant::Tolerance::DEFAULT }, &pieces, &mut out)
            .unwrap();
        assert_eq!(f64::vec(out).unwrap(), [-3.]);
        let partial = |_: std::ops::Range<usize>, emit: &mut dyn FnMut(usize, Piece<'_>)| {
            emit(0, Piece::Total(Total { items: 2, bits: 1f64.to_bits() }));
            Ok(())
        };
        let mut out = Buffer::with_capacity(dtype, 1);
        assert!(
            subtract
                .fold_pieces([1, 2, 1], Seed::Identity, Direction::Right, Settings { tolerance: rustymath::tolerant::Tolerance::DEFAULT }, &partial, &mut out)
                .is_err()
        );
        let byte = DType::Integer(Width::U8);
        let small = i16::DTYPE;
        let integer = Kernel::resolve(Subtract, Variant::checked(small), [small; 2]).unwrap();
        for (values, expected) in [([i16::MAX, -1], 32768), ([i16::MIN, 1], -32769)] {
            assert_eq!(i64::vec(fold(&integer, &[2], 0, Mapping::Linear(1), &i16::buffer(values.to_vec()))).unwrap(), [expected]);
        }
        let quotient = Kernel::resolve(rustymath::tolerant::FloorDivide(rustymath::tolerant::Tolerance::EXACT), Variant::checked(small), [small; 2]).unwrap();
        assert_eq!(i16::vec(fold(&quotient, &[3], 0, Mapping::Linear(1), &i16::buffer(vec![8, 3, 2]))).unwrap(), [8]);
        let wrapped = Kernel::resolve(Subtract, Variant { wrapping: true, ..Variant::checked(byte) }, [byte; 2]).unwrap();
        assert_eq!(u8::vec(fold(&wrapped, &[2], 0, Mapping::Linear(1), &u8::buffer(vec![0, 255]))).unwrap(), [1]);
        let range = wrapped.range_on(&[Range::of(Some(0.)), Range::of(Some(255.))], false);
        assert!(Range::of(Some(1.)).within(range.lo, range.hi));
        let complex = DType::Complex(rustymath::buffer::ComplexWidth::F64);
        let quotient = Kernel::resolve(Divide, Variant::checked(complex), [complex; 2]).unwrap();
        let data = num_complex::Complex64::buffer(vec![num_complex::Complex64::new(0., 2.), num_complex::Complex64::new(0., 1.)]);
        assert_eq!(num_complex::Complex64::vec(fold(&quotient, &[2], 0, Mapping::Linear(1), &data)).unwrap(), [num_complex::Complex64::new(2., 0.)]);
    }

    #[test]
    fn folds_keep_uncalled_values_and_scans_keep_their_carry() {
        use rustymath::{Add, tolerant::{Less, Tolerance, Tolerant}};
        let dtype = DType::Integer(Width::I64);
        let less = Kernel::resolve(Less(Tolerance::EXACT), Variant::checked(dtype), [dtype; 2]).unwrap();
        let input = [Binding::full(i64::view(&[3, 2, 1]))];
        let seed = [Binding::full(i64::view(&[7]))];
        let scalar = ReadPlan::input(0, 1);
        for (len, initial, expected) in [(0, true, 7), (1, false, 3), (3, false, 0)] {
            let plan = ReadPlan::input(0, len);
            let input = [Binding::full(i64::view(&[3, 2, 1][..len]))];
            let read = Read { sources: &input, plan: &plan };
            let seed = if initial { Seed::Tail(Read { sources: &seed, plan: &scalar }) } else { Seed::Identity };
            let mut out = Buffer::with_capacity(less.fold_dtype(dtype, len, initial.then_some(dtype)), 1);
            less.fold_read(&[len], Some(0), seed, Direction::Right, Settings { tolerance: rustymath::tolerant::Tolerance::EXACT }, read, &mut out).unwrap();
            assert_eq!(out.dtype(), if len < 2 { dtype } else { DType::Boolean });
            assert_eq!(i64::vec(Buffer::cast_results(out.view(), dtype, true).unwrap()).unwrap(), [expected]);
        }
        for inner in [1, 2] {
            let outer = rustymath_core::CHUNK / 3 + 1;
            let data: Vec<i64> = (0..outer * 3 * inner).map(|i| [3, 2, 1][i / inner % 3]).collect();
            let input = [Binding::full(i64::view(&data))];
            let plan = ReadPlan::input(0, data.len());
            for (direction, expected) in [(Direction::Right, false), (Direction::Left, true)] {
                let mut out = Buffer::with_capacity(DType::Boolean, outer * inner);
                less.fold_read(
                    &[outer, 3, inner], Some(1), Seed::Identity, direction, Settings { tolerance: Tolerance::EXACT }, Read { sources: &input, plan: &plan },
                    &mut out).unwrap();
                assert_eq!(bool::of(out.view()).unwrap(), vec![expected; outer * inner]);
            }
        }
        let plan = ReadPlan::input(0, 3);
        let read = Read { sources: &input, plan: &plan };
        let mut out = Buffer::with_capacity(less.scan_dtype(false), 3);
        less.scan([1, 3, 1], Seed::Identity, Direction::Left, Settings { tolerance: rustymath::tolerant::Tolerance::EXACT }, read, &mut out).unwrap();
        assert_eq!(i64::vec(out).unwrap(), [3, 0, 1]);
        // Packed comparisons keep raw seeds and numeric heads across word and read-chunk boundaries.
        for (dtype, tolerance) in
            [i16::DTYPE, i64::DTYPE, f32::DTYPE, f64::DTYPE].into_iter().flat_map(|dtype| [Tolerance::EXACT, Tolerance::DEFAULT].map(|t| (dtype, t))) {
                let less = Kernel::resolve(Less(tolerance), Variant::checked(dtype), [dtype; 2]).unwrap();
                let raw = Buffer::cast_results(i64::view(&[7]), dtype, true).unwrap();
                let seed = [Binding::full(raw.view())];
                for len in [0, 1, 63, 64, 65, 5000] {
                    let data: Vec<f64> = (0..len).map(|i| [-2., -1e-20, 0., 1., 1. + 1e-15, 1. + 1e-13, 2.][i % 7]).collect();
                    let typed = Buffer::cast_results(f64::view(&data), dtype, true).unwrap();
                    let data = f64::vec(Buffer::cast_results(typed.view(), f64::DTYPE, true).unwrap()).unwrap();
                    let input = [Binding::full(typed.view())];
                    let plan = ReadPlan::input(0, len);
                    for initial in [None, Some(7.)] {
                        for direction in [Direction::Left, Direction::Right] {
                            let mut ordered = data.clone();
                            if direction == Direction::Right { ordered.reverse(); }
                            let (mut carry, mut expected) = (initial, Vec::new());
                            for x in ordered {
                                let value =
                                    carry.map_or(x, |c| u8::from(if direction == Direction::Left { tolerance.less(c, x) }
                                    else { tolerance.less(x, c) }) as f64);
                                expected.push(value);
                                carry = Some(value);
                            }
                            if direction == Direction::Right { expected.reverse(); }
                            let seed = if initial.is_some() { Seed::Initial(Read { sources: &seed, plan: &scalar }) } else { Seed::Identity };
                            let mut out = Buffer::with_capacity(less.scan_dtype(initial.is_some()), len);
                            less.scan([1, len, 1], seed, direction, Settings { tolerance }, Read { sources: &input, plan: &plan }, &mut out).unwrap();
                            assert_eq!(out.dtype(), if initial.is_some() { DType::Boolean } else { dtype });
                            assert_eq!(f64::vec(Buffer::cast_results(out.view(), f64::DTYPE, true).unwrap()).unwrap(), expected);
                        }
                    }
                }
            }
        let sum = Kernel::resolve(Add, Variant::checked(DType::Integer(Width::I16)), [DType::Integer(Width::I16); 2]).unwrap();
        let narrow = [Binding::full(i16::view(&[3]))];
        let mut out = Buffer::with_capacity(sum.fold_dtype(DType::Integer(Width::I16), 1, None), 1);
        sum.fold_read(
            &[1], Some(0), Seed::Identity, Direction::Right, Settings { tolerance: rustymath::tolerant::Tolerance::DEFAULT },
            Read { sources: &narrow, plan: &scalar }, &mut out).unwrap();
        assert_eq!(i64::vec(out).unwrap(), [3]);
    }
    #[test]
    fn logical_views_compose_prepare_and_run() {
        let (shape, data) = (Layout::from([3, 2]), [0., 1., 2., 3., 4., 5.]);
        let extended = Layout::from([8]);
        let extended = view(&extended, f64::view(&data), &Mapping::Linear(1));
        assert_eq!(extended.read().plan.contiguous(1..4), Some((0, 1..4)));
        assert_eq!(extended.read().plan.contiguous(1..1), None);
        assert!(view(&shape, f64::view(&[]), &Mapping::Single).read().mapped_source().is_none());
        let fallback = ReadPlan::copy(1, 0, Mapping::Linear(1), 2, Missing::Input(ReadPlan::input(0, 1)));
        assert!(fallback.contiguous(0..2).is_none());
        assert_eq!(extended.items::<f64>().unwrap().as_ref(), &[0., 1., 2., 3., 4., 5., 0., 0.]);
        assert!(matches!(extended.read().part_counted::<i16>(2..3, true, &mut Vec::new()), Ok((rustymath::Arg::One(2), 0))));
        let sources = [Binding::window(f64::view(&data[2..4]), 2, data.len()).unwrap()];
        let source = ReadPlan::input(0, data.len());
        assert!(Read { sources: &sources, plan: &source }.rows::<f64>([3, 2]).is_none());
        let slice = source.remapped(Mapping::Steps { base: 2, steps: vec![Steps::along(1, 0), Steps::along(2, 1)].into() }, 2, Missing::Invalid);
        assert!(
            matches!(Read { sources: &sources, plan: &slice }.rows::<f64>([1, 2]).unwrap().part(0, 0, 2, true), Ok(rustymath::Arg::Many(x)) if x == &data[2..4])
        );
        assert!(Read { sources: &sources, plan: &slice }.rows::<f64>([1, 1]).is_none());
        let broadcast = Mapping::Steps { base: 0, steps: vec![Steps::along(2, 2), Steps::along(3, 0), Steps::along(2, 1)].into() };
        assert_eq!(broadcast.affine(&[2, 3, 2]), Some((0, vec![2, 0, 1])));
        assert!(broadcast.affine(&[6, 2]).is_none());
        let transpose = Mapping::Steps { base: 0, steps: vec![Steps::along(3, 1), Steps::along(2, 3)].into() };
        let x = view(&shape, f64::view(&data), &transpose);
        assert!(x.contiguous().is_none());
        assert_eq!(x.items::<f64>().unwrap().as_ref(), &[0., 3., 1., 4., 2., 5.]);
        let reshaped = Layout::from([1, 3, 2]);
        assert_eq!(x.with_layout(&reshaped).unwrap().affine().map(|(_, base, strides)| (base, strides)), Some((0, vec![0, 1, 3])));
        let reversed = Mapping::Steps { base: 0, steps: vec![Steps::Stride { start: 4, len: 3, step: -2 }, Steps::along(2, 1)].into() };
        assert_eq!(reversed.affine(shape.shape()), Some((4, vec![-2, 1])));
        let composed = transpose.compose(&reversed, shape.shape(), shape.shape()).unwrap();
        assert_eq!(view(&shape, f64::view(&data), &composed).items::<f64>().unwrap().as_ref(), &[2., 5., 1., 4., 0., 3.]);
        let add = Kernel::resolve(rustymath::Add, Variant::checked(f64::DTYPE), [f64::DTYPE; 2]).unwrap();
        let compact = || ArrayView::compact(&shape, f64::view(&data));
        assert_eq!(f64::vec(apply(&add, [x, compact()]).unwrap()).unwrap(), [0., 4., 3., 7., 6., 10.]);
        let clip = Kernel::resolve(rustymath::Clip, Variant::checked(f64::DTYPE), [f64::DTYPE; 3]).unwrap();
        let args = [
            view(&shape, f64::view(&data), &transpose), ArrayView::compact(&Layout::EMPTY, f64::view(&[1.])),
            ArrayView::compact(&Layout::EMPTY, f64::view(&[4.])),
        ];
        assert_eq!(f64::vec(apply(&clip, args).unwrap()).unwrap(), [1., 3., 1., 4., 2., 4.]);
        let row = Layout::from([3]);
        let positions = Mapping::Steps { base: 0, steps: vec![Steps::table(vec![5, 0, 3])].into() };
        let row_view = view(&row, f64::view(&data), &positions);
        assert_eq!(f64::vec(apply(&add, [row_view, compact()]).unwrap()).unwrap(), [5., 6., 2., 3., 7., 8.]);
        let storage = [f64::NAN, 1., 2., 3., f64::INFINITY];
        let sub = Mapping::Steps { base: 1, steps: vec![Steps::along(3, 1)].into() };
        let selected = view(&row, f64::view(&storage), &sub);
        assert_eq!(selected.items::<i16>().unwrap().as_ref(), &[1, 2, 3]);
        assert_eq!(selected.contiguous().unwrap().as_ptr(), f64::view(&storage).as_ptr().wrapping_add(8));
        let data = [1., f64::NAN, 2., f64::INFINITY, 3.];
        let strided = Mapping::Steps { base: 0, steps: vec![Steps::Stride { start: 4, len: 3, step: -2 }].into() };
        assert_eq!(view(&row, f64::view(&data), &strided).items::<i16>().unwrap().as_ref(), &[3, 2, 1]);
        let prefix = Layout::from([2]);
        let prefix = view(&prefix, f64::view(&data), &strided);
        assert_eq!(prefix.items::<f64>().unwrap().as_ref(), &[3., 2.]);
        assert_eq!(prefix.read().plan.contiguous(0..1), Some((0, 4..5)));
        assert_eq!(prefix.items::<i16>().unwrap().as_ref(), &[3, 2]);
        assert!(view(&Layout::from([0, 3]), f64::view(&data), &transpose).items::<f64>().unwrap().is_empty());
        assert!(Mapping::Linear(2).affine(&[3]).is_none());
        let table = |items| Mapping::Steps { base: 2, steps: vec![Steps::table(items)].into() };
        assert_eq!(table(vec![3]).affine(&[1]), Some((5, vec![0])));
        assert_eq!(table(vec![3, Steps::FILL]).affine(&[0]), Some((0, vec![0])));
        assert!(table(vec![3, Steps::FILL]).affine(&[2]).is_none() && table(vec![Steps::FILL]).affine(&[1]).is_none());
        let data = Array::new([1].into(), f64::buffer(vec![2.])).unwrap();
        let padding = rustymath::structure::pad(data.layout(), &[(1, 1)], rustymath::structure::Edge::Fill).unwrap();
        let padded = data.selected(padding.clone(), None).unwrap();
        let chosen = data.selected(padding, Some(std::sync::Arc::new(f64::buffer(vec![4.])))).unwrap();
        let axes = rustymath::stats::Axes::new(&row, &[0]).unwrap();
        for (data, expected) in [(&padded, 2. / 3.), (&chosen, 10. / 3.)] {
            assert_eq!(rustymath::stats::average(&data.view().items::<f64>().unwrap(), &[1.], &axes, [&Mapping::Linear(1), &Mapping::Single]), [expected]);
        }
        let padding = rustymath::structure::pad(chosen.layout(), &[(1, 1)], rustymath::structure::Edge::Fill).unwrap();
        let chosen = chosen.selected(padding, Some(std::sync::Arc::new(f64::buffer(vec![8.])))).unwrap();
        let args = [chosen.view(), ArrayView::compact(&Layout::EMPTY, f64::view(&[1.])), ArrayView::compact(&Layout::EMPTY, f64::view(&[10.]))];
        assert_eq!(f64::vec(apply(&clip, args).unwrap()).unwrap(), [8., 4., 2., 4., 8.]);
        for (p, run) in [(0, 0), (0, 8), (1, 0), (1, 8), (3, 2), (3, 3), (3, 8)] {
            let mut got = Vec::new();
            let tiled = rustymath::agreement::tiled_cycle(&[0u8, 1, 2][..p], &Mapping::Tiled(p), run, &mut got);
            assert!(got.iter().enumerate().all(|(i, &v)| v == (i % p) as u8));
            assert_eq!(rustymath::agreement::Period::Cycles(p).tiling(run).map(|(_, n)| n), tiled.map(|_| got.len()));
        }
    }

    #[test]
    fn owned_views_share_detach_and_release_their_base() {
        use rustymath::structure::{self, Selector};
        let mut base = Array::new([2, 3].into(), i64::buffer((0..6).collect())).unwrap();
        let transposed = base.selected(structure::transpose(base.layout(), &[1, 0]).unwrap(), None).unwrap();
        assert_eq!(base.view().sources()[0].view.as_ptr(), transposed.view().sources()[0].view.as_ptr());
        assert_eq!(transposed.view().items::<i64>().unwrap().as_ref(), &[0, 3, 1, 4, 2, 5]);
        let reshaped = base.reshape([6].into()).unwrap();
        assert_eq!(base.view().sources()[0].view.as_ptr(), reshaped.view().sources()[0].view.as_ptr());
        let mut tail = reshaped.selected(structure::select_axis(reshaped.layout(), 0, Selector::Range { start: 2, len: 3, step: 1 }).unwrap(), None).unwrap();
        assert_eq!(tail.view().sources()[0].view.len(), 6);
        let compact = tail.compact();
        assert_eq!(compact.view().sources()[0].view.len(), 3);
        assert_eq!(compact.view().items::<i64>().unwrap().as_ref(), &[2, 3, 4]);
        let (_, moved) = tail.clone().into_compact();
        assert_eq!(moved.len(), 3);
        i64::of_mut(base.make_mut()).unwrap()[2] = 20;
        assert_eq!(tail.view().items::<i64>().unwrap().as_ref(), &[2, 3, 4]);
        let scalar = Array::new(Layout::EMPTY, i64::buffer(vec![99])).unwrap();
        tail.assign(&structure::select_axis(tail.layout(), 0, Selector::At(1)).unwrap(), &scalar).unwrap();
        assert_eq!(tail.view().items::<i64>().unwrap().as_ref(), &[2, 99, 4]);
        assert_eq!(reshaped.view().items::<i64>().unwrap().as_ref(), &[0, 1, 2, 3, 4, 5]);
        assert_eq!(Array::differences(transposed.view(), 1).unwrap().view().items::<i64>().unwrap().as_ref(), &[3, 3, 3]);
        assert_eq!(transposed.reshape([6].into()).unwrap().view().items::<i64>().unwrap().as_ref(), &[0, 3, 1, 4, 2, 5]);
    }

    fn characters<K: Formula<2>>(k: K, x: &Buffer, y: &Buffer) -> Result<Buffer, Error> {
        let (lx, ly) = (Layout::from([x.len()]), Layout::from([y.len()]));
        let dtype = x.dtype().common(y.dtype()).unwrap_or(DType::Integer(Width::I64));
        let kernel = Kernel::resolve(k, Variant::checked(dtype), [x.dtype(), y.dtype()])?;
        error::checked(|| apply(&kernel, [ArrayView::compact(&lx, x.view()), ArrayView::compact(&ly, y.view())]))
    }

    #[test]
    fn characters_compute_as_code_points() {
        use rustymath::{Add, Subtract, buffer::IntBuf, reduce::{Maximum, Minimum}, tolerant::{Less, Tolerance}};
        let text = |s: &str| Buffer::Characters(s.chars().collect());
        let (ab, ba, ints) = (text("ab"), text("ba"), Buffer::Integers(IntBuf::I64(vec![1, 2])));
        assert_eq!(bool::vec(characters(Less(Tolerance::DEFAULT), &ab, &ba).unwrap()), Some(vec![true, false]));
        assert_eq!(char::vec(characters(Maximum, &ab, &ba).unwrap()), Some(vec!['b', 'b']));
        assert_eq!(i32::vec(characters(Subtract, &ba, &ab).unwrap()), Some(vec![1, -1]));
        assert_eq!(char::vec(characters(Add, &ab, &ints).unwrap()), Some(vec!['b', 'd']));
        assert_eq!(char::vec(characters(Add, &ints, &ab).unwrap()), Some(vec!['b', 'd']));
        assert!(characters(Add, &ab, &ba).is_err() && characters(Subtract, &ints, &ab).is_err());
        assert_eq!(bool::vec(characters(Less(Tolerance::DEFAULT), &ints, &ab).unwrap()), Some(vec![true, true]));
        assert_eq!(char::vec(characters(Maximum, &ints, &ab).unwrap()), Some(vec!['a', 'b']));
        assert_eq!(i64::vec(characters(Minimum, &ab, &ints).unwrap()), Some(vec![1, 2]));
        assert!(characters(Add, &text("\u{10FFFF}"), &i64::buffer(vec![1])).is_err());
        let offsets = f64::buffer(vec![0.5, 1.000000000000001]);
        let kernel = Kernel::resolve(Add, Variant::checked(offsets.dtype()), [ab.dtype(), offsets.dtype()]).unwrap();
        let layout = Layout::from([2]);
        let (chars, offsets) = (ArrayView::compact(&layout, ab.view()), ArrayView::compact(&layout, offsets.view()));
        let mut output = Buffer::with_capacity(DType::Character, 2);
        kernel.map(&[chars.read(), offsets.read()], 1..2, Settings { tolerance: rustymath::tolerant::Tolerance::DEFAULT }, &mut output).unwrap();
        assert_eq!(char::of(output.view()), Some(&['c'][..]));
        assert!(kernel.map(&[chars.read(), offsets.read()], 0..1, Settings { tolerance: rustymath::tolerant::Tolerance::DEFAULT }, &mut output).is_err());
        let repeated = view(&layout, f64::view(&[1.]), &Mapping::Single);
        assert_eq!(char::vec(apply(&kernel, [ArrayView::compact(&layout, ab.view()), repeated]).unwrap()), Some(vec!['b', 'c']));
        let seed = f64::buffer(vec![0.5]);
        let seed = ArrayView::compact(&Layout::EMPTY, seed.view());
        assert!(
            kernel
                .scan(
                    [1, 2, 1], Seed::Initial(seed.read()), Direction::Left, Settings { tolerance: rustymath::tolerant::Tolerance::DEFAULT }, chars.read(),
                    &mut output
                )
                .is_err()
        );
        let (empty, chosen) = (text(""), text("x"));
        let kernel = Kernel::resolve(Add, Variant::checked(ints.dtype()), [DType::Character, ints.dtype()]).unwrap();
        for (fill, want) in [(Missing::Default, vec!['!', '"']), (Missing::Scalar(1), vec!['y', 'z'])] {
            let plan = ReadPlan::copy(0, 0, Mapping::Tiled(0), 2, fill);
            let chars = ArrayView::new(&layout, vec![Binding::full(empty.view()), Binding::full(chosen.view())], plan).unwrap();
            let result = apply(&kernel, [chars, ArrayView::compact(&layout, ints.view())]).unwrap();
            assert_eq!(char::vec(result), Some(want));
        }
    }
}

mod optimize {
    use rustymath::optimize::*;
    use std::convert::Infallible;

    /// Rosenbrock's function, whose curved valley has its minimum of 0 at (1, 1).
    fn rosenbrock(x: &[f64]) -> Result<f64, Infallible> { Ok((1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0] * x[0]).powi(2)) }

    fn rosenbrock_gradient(x: &[f64], g: &mut [f64]) -> Result<(), Infallible> {
        (g[0], g[1]) = (-2.0 * (1.0 - x[0]) - 400.0 * x[0] * (x[1] - x[0] * x[0]), 200.0 * (x[1] - x[0] * x[0]));
        Ok(())
    }

    /// The largest distance of `x` from `to` in any variable.
    fn off(x: &[f64], to: &[f64]) -> f64 { x.iter().zip(to).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max) }

    #[test]
    fn methods_find_minimums() {
        let (lower, upper) = ([-2.0, -2.0], [2.0, 2.0]);
        let boxed = Some(Bounds { lower: &lower, upper: &upper });
        for (method, bounds) in
            [(Method::NelderMead, None), (Method::NelderMead, boxed), (Method::Powell, None), (Method::Powell, boxed), (Method::Evolution, boxed)] {
                let found = minimize(&mut rosenbrock, &[-1.2, 1.0], &Options { method: Some(method), bounds, ..Default::default() }).unwrap();
                assert!(found.converged && off(&found.x, &[1.0, 1.0]) < 1e-6, "{method:?} {bounds:?}: {found:?}");
            }
        // With a gradient and no bounds, `minimize` runs L-BFGS.
        let found = minimize(&mut Differentiable { value: rosenbrock, derivative: rosenbrock_gradient }, &[-1.2, 1.0], &Options::default()).unwrap();
        assert!(found.converged && off(&found.x, &[1.0, 1.0]) < 1e-6, "L-BFGS: {found:?}");
        // One variable runs Brent's method, which brackets the minimum or stops at a bound.
        let mut parabola = |x: &[f64]| Ok::<_, Infallible>((x[0] - 2.0).powi(2) + 1.0);
        let found = minimize(&mut parabola, &[10.0], &Options::default()).unwrap();
        assert!(found.converged && off(&found.x, &[2.0]) < 1e-6 && found.evaluations < 40, "{found:?}");
        let found = minimize(&mut parabola, &[0.0], &Options { bounds: Some(Bounds { lower: &[-1.0], upper: &[1.5] }), ..Default::default() }).unwrap();
        assert!(found.converged && found.x == [1.5] && found.value == 1.25, "{found:?}");
        // A minimum outside the bounds gives the nearest bound, and f32 works at its own precision.
        let mut bowl = |x: &[f32]| Ok::<_, Infallible>((x[0] - 3.0).powi(2) + (x[1] + 1.0).powi(2));
        let corner = Some(Bounds { lower: &[0.0, 0.0], upper: &[2.0, 2.0] });
        for method in [Method::Powell, Method::NelderMead] {
            let found = minimize(&mut bowl, &[0.0f32, 0.0], &Options { method: Some(method), bounds: corner, ..Default::default() }).unwrap();
            assert!(found.converged && found.x[0] == 2.0 && found.x[1].abs() < 1e-3, "{method:?}: {found:?}");
        }
        // A start at a bound, in a range narrower than the first step, still moves away from that bound.
        let narrow = Some(Bounds { lower: &[0.0, 0.0], upper: &[0.05, 0.05] });
        let found = minimize(&mut bowl, &[0.0f32, 0.0], &Options { method: Some(Method::NelderMead), bounds: narrow, ..Default::default() }).unwrap();
        assert!(found.converged && found.x == [0.05, 0.0], "narrow: {found:?}");
        // Powell's replaced directions can point out of an active bound, so a stalled round restarts from the coordinate directions.
        let (lower, upper) = ([f64::NEG_INFINITY, 0.0], [0.8, f64::INFINITY]);
        for method in [Method::Powell, Method::NelderMead] {
            let bounds = Some(Bounds { lower: &lower, upper: &upper });
            let found = minimize(&mut rosenbrock, &[0.5, 0.5], &Options { method: Some(method), bounds, ..Default::default() }).unwrap();
            assert!(found.converged && off(&found.x, &[0.8, 0.64]) < 1e-6, "{method:?}: {found:?}");
        }
        let found = minimize(&mut bowl, &[0.0f32, 0.0], &Options::default()).unwrap();
        assert!(found.converged && (found.x[0] - 3.0).abs() < 1e-3 && (found.x[1] + 1.0).abs() < 1e-3, "{found:?}");
        // Differential evolution handles wide finite bounds without overflowing width or midpoint arithmetic.
        fn wide_de<F: rustymath::Native + std::fmt::Debug>(top: F) {
            let mut neg = false;
            let mut l1 = |x: &[F]| { neg |= x[0] < F::zero(); Ok::<_, Infallible>(F::narrow(0.25) * x[0].abs() + F::narrow(0.25) * x[1].abs()) };
            let (lo, hi) = ([-top, -top], [top, top]);
            let found = minimize(
                &mut l1, &hi, &Options { method: Some(Method::Evolution), bounds: Some(Bounds { lower: &lo, upper: &hi }), population: Some(12),
                    evaluations: Some(60), ..Default::default() }).unwrap();
            assert!(neg && found.value < F::narrow(0.5) * top, "wide DE: {found:?}");
        }
        wide_de(1e308f64);
        wide_de(3e38f32);
    }

    #[test]
    fn defaults_limits_and_failures() {
        use Method::*;
        let minimizing = [(1, true, false), (2, true, false), (2, true, true), (2, false, true), (2, false, false)];
        let choices = minimizing.map(|(n, gradient, bounded)| Method::choose(Task::Minimize { gradient }, n, bounded));
        assert_eq!(choices, [Brent, Lbfgs, Powell, Powell, NelderMead]);
        // Solving picks Brent's method for one equation in one variable, and solving linear equations picks MINRES for least squares.
        let solving = [(Task::Solve { residuals: 1 }, 1), (Task::Solve { residuals: 3 }, 2), (Task::Linear { equations: 3, adjoint: false }, 3)];
        let least_squares = [(Task::Linear { equations: 3, adjoint: true }, 3), (Task::Linear { equations: 5, adjoint: true }, 3)];
        let choices = solving.into_iter().chain(least_squares).map(|(task, n)| Method::choose(task, n, false)).collect::<Vec<_>>();
        assert_eq!(choices, [Brent, LevenbergMarquardt, Gmres, Minres, Minres]);
        assert_eq!(
            Options::<f64> { method: Some(Cg), ..Default::default() }.check(Task::Minimize { gradient: false }, 2).unwrap_err().message,
            "that method solves equations, and doesn't minimize"
        );
        // A search that runs out of evaluations returns its best point so far, unconverged.
        let found = minimize(&mut rosenbrock, &[-1.2, 1.0], &Options { evaluations: Some(25), ..Default::default() }).unwrap();
        assert!(!found.converged && found.evaluations == 25 && found.value < rosenbrock(&[-1.2, 1.0]).unwrap(), "{found:?}");
        // An error from the objective ends the search.
        let mut calls = 0;
        let mut failing = |x: &[f64]| { calls += 1; if calls > 10 { Err("stopped") } else { Ok(x[0] * x[0] + x[1] * x[1]) } };
        assert_eq!(minimize(&mut failing, &[3.0, 1.0], &Options::default()), Err("stopped"));
        // NaN counts as +∞, so the search stays where the objective is defined.
        let mut holed = |x: &[f64]| Ok::<_, Infallible>(if x[0] < 0.5 { f64::NAN } else { x[0] * x[0] + x[1] * x[1] });
        let found = minimize(&mut holed, &[2.0, 2.0], &Options::default()).unwrap();
        assert!(found.converged && off(&found.x, &[0.5, 0.0]) < 1e-6, "{found:?}");
        // Reversed bounds, and a tolerance that isn't a positive number, are errors that a binding reports.
        let reversed = Options { bounds: Some(Bounds { lower: &[1.0], upper: &[0.0] }), ..Default::default() };
        assert_eq!(reversed.check(Task::Minimize { gradient: false }, 1).unwrap_err().message, "each lower limit must be at most its upper limit");
        assert_eq!(
            Options { tolerance: Some(0.0), ..Default::default() }.check(Task::Minimize { gradient: false }, 1).unwrap_err().message,
            "the tolerance must be a positive number"
        );
    }

    /// The sum of squares, as an objective that records how many points each call evaluates.
    struct Recorded(Vec<usize>);

    impl Objective<f64> for Recorded {
        type Error = Infallible;
        fn value(&mut self, x: &[f64]) -> Result<f64, Infallible> { self.0.push(1); Ok(x.iter().map(|v| v * v).sum()) }
        fn batch(&self) -> bool { true }
        fn values(&mut self, xs: &[f64], out: &mut [f64]) -> Result<(), Infallible> {
            self.0.push(out.len());
            let n = xs.len() / out.len();
            for (y, x) in out.iter_mut().zip(xs.chunks_exact(n)) { *y = x.iter().map(|v| v * v).sum() }
            Ok(())
        }
    }

    #[test]
    fn batches() {
        // Nelder–Mead evaluates its first simplex in one call, and differential evolution each generation.
        let mut simplex = Recorded(Vec::new());
        minimize(&mut simplex, &[1.0, 2.0, 3.0], &Options::default()).unwrap();
        assert_eq!(simplex.0[0], 4);
        let (lower, upper) = ([-5.0; 3], [5.0; 3]);
        let mut evolving = Recorded(Vec::new());
        let options =
            Options { method: Some(Method::Evolution), bounds: Some(Bounds { lower: &lower, upper: &upper }), population: Some(12), ..Default::default() };
        let found = minimize(&mut evolving, &[1.0, 2.0, 3.0], &options).unwrap();
        assert!(found.converged && off(&found.x, &[0.0; 3]) < 1e-6 && evolving.0.iter().filter(|&&k| k == 12).count() > 2, "{found:?}");
    }

    /// `f` as a mapping of one variable to one value.
    fn scalar<F: Copy>(f: impl Fn(F) -> F) -> impl FnMut(&[F], &mut [F]) -> Result<(), Infallible> { move |x, out| { out[0] = f(x[0]); Ok(()) } }

    /// `solve` from `start`, after evaluating `mapping` there for its `residuals` first values, as a caller does.
    fn solved<F: rustymath::Native + rustymath::linalg::Factor, M: Mapping<F>>(
        mapping: &mut M, start: &[F], residuals: usize, options: &Options<'_, F>) -> Result<Found<Vec<F>, F>, M::Error> {
        let mut first = vec![F::zero(); residuals];
        mapping.value(start, &mut first)?;
        solve(mapping, start, &first, options)
    }

    #[test]
    fn roots() {
        let options = Options::default();
        // Finite bounds are the bracket. Without them, the search steps outward from the start until the signs differ.
        let bracket = Options { bounds: Some(Bounds { lower: &[0.0], upper: &[1.0] }), ..options };
        let found = solved(&mut scalar(|x: f64| x.cos() - x), &[0.0], 1, &bracket).unwrap();
        assert!(found.converged && (found.x[0] - 0.739_085_133_215_160_6).abs() < 1e-8 && found.evaluations < 12, "{found:?}");
        let found = solved(&mut scalar(|x: f64| x.cos() - x), &[-20.0], 1, &options).unwrap();
        assert!(found.converged && (found.x[0] - 0.739_085_133_215_160_6).abs() < 1e-8, "{found:?}");
        let found = solved(&mut scalar(|x: f32| x * x * x - 2.0), &[0.0f32], 1, &Options::default()).unwrap();
        assert!(found.converged && (found.x[0] - 2f32.cbrt()).abs() < 1e-3, "{found:?}");
        let found = solved(&mut scalar(|x: f64| x.sinh()), &[3.0], 1, &options).unwrap();
        assert!(found.converged && found.x[0].abs() < 1e-15, "{found:?}");
        // A step into negative numbers, where √ is NaN, halves back until the value is defined, and so finds the root at 1/9.
        let found = solved(&mut scalar(|x: f64| 1.0 / x.sqrt() - 3.0), &[1.0], 1, &options).unwrap();
        assert!(found.converged && (found.x[0] - 1.0 / 9.0).abs() < 1e-8, "{found:?}");
        // A bracket whose ends have the same sign fails, and gives the point nearest zero of the three evaluated: the start and the ends.
        let same = Options { bounds: Some(Bounds { lower: &[-1.0], upper: &[2.0] }), ..options };
        let found = solved(&mut scalar(|x: f64| x * x + 1.0), &[0.0], 1, &same).unwrap();
        assert!(!found.converged && found.x == [0.0] && found.evaluations == 3, "{found:?}");
        assert_eq!(solved(&mut |_: &[f64], _: &mut [f64]| Err::<(), _>("stopped"), &[0.0], 1, &options), Err("stopped"));
    }

    #[test]
    fn nonlinear_systems() {
        let options = Options::default();
        // y = a e^(b x) through five points that it fits exactly, from a start far off.
        let xs = [0.0, 0.5, 1.0, 1.5, 2.0];
        let mut curve = |p: &[f64], r: &mut [f64]| {
            for (r, &x) in r.iter_mut().zip(&xs) { *r = p[0] * (p[1] * x).exp() - 2.0 * (0.3 * x).exp() }
            Ok::<_, Infallible>(())
        };
        let found = solved(&mut curve, &[1.0, 1.0], 5, &options).unwrap();
        assert!(found.converged && off(&found.x, &[2.0, 0.3]) < 1e-8 && found.value < 1e-10, "{found:?}");
        // With a Jacobian–vector product and more residuals than variables, the Jacobian comes from it, column by column, in place of forward differences.
        struct Curve<'a>(&'a [f64]);
        impl Mapping<f64> for Curve<'_> {
            type Error = Infallible;
            fn value(&mut self, p: &[f64], r: &mut [f64]) -> Result<(), Infallible> {
                for (r, &x) in r.iter_mut().zip(self.0) { *r = p[0] * (p[1] * x).exp() - 2.0 * (0.3 * x).exp() }
                Ok(())
            }
            fn has_jvp(&self) -> bool { true }
            fn jvp(&mut self, v: &[f64], p: &[f64], out: &mut [f64]) -> Result<bool, Infallible> {
                for (o, &x) in out.iter_mut().zip(self.0) { *o = (v[0] + v[1] * p[0] * x) * (p[1] * x).exp() }
                Ok(true)
            }
        }
        let forward = solved(&mut Curve(&xs), &[1.0, 1.0], 5, &options).unwrap();
        assert!(forward.converged && off(&forward.x, &[2.0, 0.3]) < 1e-8 && forward.evaluations < found.evaluations, "{forward:?}");
        // Rosenbrock's function as two equations, 10 (y - x²) = 0 and 1 - x = 0, whose root is (1, 1). With a vector–Jacobian product, the Jacobian comes from it, row by row, in place of forward differences.
        let rosen = |p: &[f64], r: &mut [f64]| { (r[0], r[1]) = (10.0 * (p[1] - p[0] * p[0]), 1.0 - p[0]); Ok::<_, Infallible>(()) };
        let differenced = solved(&mut { rosen }, &[-1.2, 1.0], 2, &options).unwrap();
        assert!(differenced.converged && off(&differenced.x, &[1.0, 1.0]) < 1e-10, "{differenced:?}");
        let vjp = |u: &[f64], p: &[f64], g: &mut [f64]| { (g[0], g[1]) = (-20.0 * p[0] * u[0] - u[1], 10.0 * u[0]); Ok::<_, Infallible>(()) };
        let exact = solved(&mut Differentiable { value: rosen, derivative: vjp }, &[-1.2, 1.0], 2, &options).unwrap();
        assert!(exact.converged && off(&exact.x, &[1.0, 1.0]) < 1e-10 && exact.evaluations < differenced.evaluations, "{exact:?}");
        // Data that no line fits gives the least-squares line, as `lstsq` gives it.
        let (t, y) = ([0.0, 1.0, 2.0, 3.0, 4.0], [1.0, 2.9, 5.2, 6.8, 9.1]);
        let mut line = |c: &[f64], r: &mut [f64]| { for i in 0..5 { r[i] = c[0] + c[1] * t[i] - y[i] } Ok::<_, Infallible>(()) };
        let found = solved(&mut line, &[0.0, 0.0], 5, &options).unwrap();
        let design: Vec<f64> = t.iter().flat_map(|&t| [1.0, t]).collect();
        let (best, _) = rustymath::linalg::lstsq(&design, &y, [5, 2], 1);
        assert!(found.converged && off(&found.x, &best) < 1e-7, "{found:?}");
        // Residuals a million times larger change nothing: the damping scales with the Jacobian's columns.
        let mut steep = |p: &[f64], r: &mut [f64]| { for i in 0..2 { r[i] = 1e6 * (p[i] - 2.0) } Ok::<_, Infallible>(()) };
        let found = solved(&mut steep, &[1.0, 1.0], 2, &options).unwrap();
        assert!(found.converged && off(&found.x, &[2.0, 2.0]) < 1e-8, "{found:?}");
        // Where the residuals are infinite, or every difference for the Jacobian is NaN, the gradient test can't pass.
        let mut pole = |p: &[f64], r: &mut [f64]| { (r[0], r[1]) = (1.0 / p[0] - 1.0, p[1] - 1.0); Ok::<_, Infallible>(()) };
        let found = solved(&mut pole, &[0.0, 0.0], 2, &options).unwrap();
        assert!(!found.converged, "{found:?}");
        let mut edge = |p: &[f64], r: &mut [f64]| { for i in 0..2 { r[i] = (1.0 - p[i]).sqrt() - 0.5 } Ok::<_, Infallible>(()) };
        let found = solved(&mut edge, &[1.0, 1.0], 2, &options).unwrap();
        assert!(!found.converged, "{found:?}");
        // A search that runs out of evaluations returns its best point so far, and an error from the function ends it.
        let found = solved(&mut curve, &[1.0, 1.0], 5, &Options { evaluations: Some(6), ..options }).unwrap();
        assert!(!found.converged && found.evaluations == 6, "{found:?}");
        assert_eq!(solved(&mut |_: &[f64], _: &mut [f64]| Err::<(), _>("stopped"), &[0.0, 0.0], 2, &options), Err("stopped"));
        let bounded = Options { bounds: Some(Bounds { lower: &[0.0; 2], upper: &[1.0; 2] }), ..options };
        assert_eq!(bounded.check(Task::Solve { residuals: 5 }, 2).unwrap_err().message, "Levenberg–Marquardt takes no bounds");
    }

    /// A uniform number from -0.5 to 0.5, the `i`th of a fixed sequence.
    fn uniform(i: usize) -> f64 { (super::support::random(i as u64) >> 11) as f64 / (1u64 << 53) as f64 - 0.5 }

    /// AᵀA + I for an `n`×`n` matrix A of the `uniform` numbers from the `first`th on, which is symmetric positive definite.
    fn positive_definite(n: usize, first: usize) -> Vec<f64> {
        let a: Vec<f64> = (first..first + n * n).map(uniform).collect();
        (0..n * n).map(|k| (0..n).map(|l| a[l * n + k / n] * a[l * n + k % n]).sum::<f64>() + if k % (n + 1) == 0 { 1.0 } else { 0.0 }).collect()
    }

    /// The products of the matrix `a`, whose rows hold `cols` items, with vectors.
    fn product(a: &[f64], cols: usize) -> impl FnMut(&[f64], &mut [f64]) -> Result<(), Infallible> + '_ {
        move |v, out| { for (i, o) in out.iter_mut().enumerate() { *o = (0..cols).map(|j| a[i * cols + j] * v[j]).sum() } Ok(()) }
    }

    /// The products of the transpose of `a`, whose rows hold `cols` items, with vectors, as a vector–Jacobian product.
    fn transposed(a: &[f64], cols: usize) -> impl FnMut(&[f64], &[f64], &mut [f64]) -> Result<(), Infallible> + '_ {
        move |u, _, out| {
            for (j, o) in out.iter_mut().enumerate() { *o = u.iter().enumerate().map(|(i, &u)| a[i * cols + j] * u).sum() }
            Ok(())
        }
    }

    #[test]
    fn linear_systems() {
        let n = 30;
        let tight = Options { tolerance: Some(1e-12), ..Default::default() };
        let random: Vec<f64> = (0..n * n).map(uniform).collect();
        let spd = positive_definite(n, 0);
        let general: Vec<f64> = (0..n * n).map(|k| random[k] + if k % (n + 1) == 0 { 4.0 } else { 0.0 }).collect();
        let b: Vec<f64> = (1000..1000 + n).map(uniform).collect();
        let zeros = vec![0.0; n];
        // CG, MINRES and GMRES on a symmetric positive definite system, and GMRES, the default for a square system, on a general one.
        for method in [Method::Cg, Method::Minres, Method::Gmres] {
            let found = solve_linear(&mut product(&spd, n), &b, &zeros, &Options { method: Some(method), ..tight }).unwrap();
            let exact = rustymath::linalg::solve(&spd, &b, [n, n], 1);
            assert!(found.converged && off(&found.x, &exact) < 1e-9 && found.value < 1e-10, "{method:?}: {found:?}");
        }
        let found = solve_linear(&mut product(&general, n), &b, &zeros, &tight).unwrap();
        let exact = rustymath::linalg::solve(&general, &b, [n, n], 1);
        assert!(found.converged && off(&found.x, &exact) < 1e-9 && found.evaluations > 20, "{found:?}");
        // Least squares on a tall system, by MINRES, the default, and by CG on the normal equations, against `lstsq`.
        let (m, k) = (60, 20);
        let tall: Vec<f64> = (5000..5000 + m * k).map(uniform).collect();
        let y: Vec<f64> = (9000..9000 + m).map(uniform).collect();
        let (best, _) = rustymath::linalg::lstsq(&tall, &y, [m, k], 1);
        for method in [None, Some(Method::Cg)] {
            let mut a = Differentiable { value: product(&tall, k), derivative: transposed(&tall, k) };
            let found = solve_linear(&mut a, &y, &vec![0.0; k], &Options { method, ..tight }).unwrap();
            assert!(found.converged && off(&found.x, &best) < 1e-8, "{method:?}: {found:?}");
        }
        assert_eq!(
            Options::<f64>::default().check(Task::Linear { equations: m, adjoint: false }, k).unwrap_err().message,
            "least squares needs products with the transpose"
        );
        // A right-hand side of zeros gives zeros, from any start.
        let found = solve_linear(&mut product(&spd, n), &zeros, &b, &tight).unwrap();
        assert!(found.converged && found.x == zeros, "{found:?}");
        // A solve that runs out of products returns its last iterate, and an error from a product ends it.
        let found = solve_linear(&mut product(&general, n), &b, &zeros, &Options { evaluations: Some(5), ..tight }).unwrap();
        assert!(!found.converged && found.evaluations == 6, "{found:?}");
        assert_eq!(solve_linear(&mut |_: &[f64], _: &mut [f64]| Err::<(), _>("stopped"), &b, &zeros, &tight), Err("stopped"));
    }

    /// The matrix `a`, whose rows hold `cols` items, as a mapping that gives its transpose's products where `adjoint`. Where `diagonal` isn't empty, its preconditioner is Jacobi's, which divides by `diagonal`.
    struct Dense<'a> { a: &'a [f64], cols: usize, adjoint: bool, diagonal: Vec<f64> }

    impl Mapping<f64> for Dense<'_> {
        type Error = Infallible;
        fn value(&mut self, v: &[f64], out: &mut [f64]) -> Result<(), Infallible> { product(self.a, self.cols)(v, out) }
        fn has_vjp(&self) -> bool { self.adjoint }
        fn vjp(&mut self, u: &[f64], x: &[f64], out: &mut [f64]) -> Result<(), Infallible> { transposed(self.a, self.cols)(u, x, out) }
        fn has_preconditioner(&self) -> bool { !self.diagonal.is_empty() }
        fn precondition(&mut self, v: &[f64], out: &mut [f64]) -> Result<(), Infallible> { for i in 0..v.len() { out[i] = v[i] / self.diagonal[i] } Ok(()) }
    }

    #[test]
    fn preconditioners() {
        // A symmetric positive definite matrix whose diagonal spans four orders of magnitude. Jacobi's preconditioner, the reciprocal of the diagonal, cuts the products that each method needs.
        let n = 40;
        let scale: Vec<f64> = (0..n).map(|i| 10f64.powf(2.0 * i as f64 / (n - 1) as f64)).collect();
        let core = positive_definite(n, 20_000);
        let a: Vec<f64> = (0..n * n).map(|k| core[k] * scale[k / n] * scale[k % n]).collect();
        let b: Vec<f64> = (30_000..30_000 + n).map(uniform).collect();
        let diagonal: Vec<f64> = (0..n).map(|i| a[i * (n + 1)]).collect();
        let options = Options { tolerance: Some(1e-10), evaluations: Some(10_000), ..Default::default() };
        let exact = rustymath::linalg::solve(&a, &b, [n, n], 1);
        let size = exact.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        for method in [Method::Cg, Method::Minres, Method::Gmres] {
            let options = Options { method: Some(method), ..options };
            let plain = solve_linear(&mut Dense { a: &a, cols: n, adjoint: false, diagonal: vec![] }, &b, &vec![0.0; n], &options).unwrap();
            let fast = solve_linear(&mut Dense { a: &a, cols: n, adjoint: false, diagonal: diagonal.clone() }, &b, &vec![0.0; n], &options).unwrap();
            assert!(fast.converged && off(&fast.x, &exact) < 1e-6 * size && 2 * fast.evaluations < plain.evaluations, "{method:?}: {plain:?} {fast:?}");
        }
        // Least squares with columns of very different sizes, where M approximates (AᵀA)⁻¹ by the reciprocals of the columns' squared norms.
        let (m, k) = (200, 60);
        let tall: Vec<f64> = (40_000..40_000 + m * k).map(|i| uniform(i) * 10f64.powf(3.0 * (i % k) as f64 / (k - 1) as f64)).collect();
        let y: Vec<f64> = (50_000..50_000 + m).map(uniform).collect();
        let squares: Vec<f64> = (0..k).map(|j| (0..m).map(|i| tall[i * k + j] * tall[i * k + j]).sum()).collect();
        let (best, _) = rustymath::linalg::lstsq(&tall, &y, [m, k], 1);
        let size = best.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let plain = solve_linear(&mut Dense { a: &tall, cols: k, adjoint: true, diagonal: vec![] }, &y, &vec![0.0; k], &options).unwrap();
        let fast = solve_linear(&mut Dense { a: &tall, cols: k, adjoint: true, diagonal: squares }, &y, &vec![0.0; k], &options).unwrap();
        assert!(fast.converged && off(&fast.x, &best) < 1e-6 * size && 2 * fast.evaluations < plain.evaluations, "{plain:?} {fast:?}");
    }
}

mod polynomial {
    use half::f16;
    use num_complex::Complex;
    use rustymath::polynomial::*;

    #[test]
    fn polynomials() {
        // Mixed radix: each step multiplies by its own base, and the first base goes unused.
        assert_eq!(decode(&[9.0, 2.0, 2.0], &[1.0, 0.0, 1.5, 1.0, 1.0, 1.0]), [5.5, 7.0]);
        // (x - 1)(x - 2), with a trailing zero that infinity never meets.
        let (c, mut y) = ([2.0, -3.0, 1.0, 0.0], vec![]);
        evaluate(&c, &[0.0, 1.5, 3.0, f64::INFINITY], &mut y);
        assert_eq!(y, [2.0, -0.25, 2.0, f64::INFINITY]);
        let mut y = vec![];
        evaluate(&[0.0], &[1.0, 2.0], &mut y);
        assert_eq!(y, [0.0; 2]);

        // Across block boundaries, at f32 and f16, against f64.
        let k = [0.5, -1.25, 0.75, 2.0, -0.125];
        let x: Vec<f64> = (0..1000).map(|i| i as f64 / 250.0 - 2.0).collect();
        let (mut want, mut got, mut half) = (vec![], vec![], vec![]);
        evaluate(&k, &x, &mut want);
        evaluate(&k.map(|k| k as f32), &x.iter().map(|&x| x as f32).collect::<Vec<f32>>(), &mut got);
        assert!(got.iter().zip(&want).all(|(&g, &w)| (g as f64 - w).abs() <= 1e-5 * w.abs().max(1.0)));
        evaluate(&k.map(f16::from_f64), &x.iter().map(|&x| f16::from_f64(x)).collect::<Vec<f16>>(), &mut half);
        assert!(half.iter().zip(&want).all(|(&g, &w)| (g.to_f64() - w).abs() <= 1e-2 * w.abs().max(1.0)));

        let r = roots(&c.map(|k| Complex::new(k, 0.0))).unwrap();
        assert!(r[0].im == 0.0 && r[1].im == 0.0 && (r[0].re - 1.0).abs() < 1e-12 && (r[1].re - 2.0).abs() < 1e-12);
        // x² + 1, and a polynomial with complex coefficients, (x - i)(x - 2).
        let r = roots(&[1.0f32, 0.0, 1.0].map(|k| Complex::new(k, 0.0))).unwrap();
        assert!(r.iter().all(|z| z.re.abs() < 1e-6 && (z.im.abs() - 1.0).abs() < 1e-6));
        let r = roots(&from_roots(Complex::new(1.0, 0.0), &[Complex::new(0.0, 1.0), Complex::new(2.0, 0.0)]).unwrap()).unwrap();
        assert!((r[0] - Complex::new(0.0, 1.0)).norm() < 1e-12 && (r[1] - Complex::new(2.0, 0.0)).norm() < 1e-12);
        assert!(roots::<f64>(&[Complex::new(3.0, 0.0)]).unwrap().is_empty());
        // 1 + ∞x has the root -1/∞, which is -0.
        let r = roots(&[1.0, f64::INFINITY].map(|k| Complex::new(k, 0.0))).unwrap();
        assert!(r.len() == 1 && r[0].re == 0.0 && r[0].re.is_sign_negative() && r[0].im == 0.0);

        assert_eq!(from_roots(1.0, &[1.0, 2.0]).unwrap(), [2.0, -3.0, 1.0]);
        assert_eq!(derivative(&[2.0, -3.0, 1.0]).unwrap(), [-3.0, 2.0]);
        let f = fit(&[0.0f64, 1.0, 2.0, 3.0, 4.0], &[2.0, 0.0, 0.0, 2.0, 6.0], 2);
        assert!(f.iter().zip([2.0, -3.0, 1.0]).all(|(&a, b)| (a - b).abs() < 1e-12));
    }
}

mod random {
    use rustymath::Arg;
    use rustymath::random::*;

    #[test]
    fn rolls_and_deals() {
        let mut rng = super::support::seeded(1);
        let mut out = vec![9];
        roll(Arg::One(6), 60_000, &mut rng, &mut out);
        assert_eq!(out[0], 9);
        let counts = (0..6).map(|k| out[1..].iter().filter(|&&r| r == k).count());
        assert!(counts.into_iter().all(|c| (9_000..11_000).contains(&c)));
        let bounds: Vec<u64> = (1..=1000).chain([1 << 62, (1 << 63) + 1, u64::MAX]).collect();
        let mut rolls = Vec::new();
        roll(Arg::Many(&bounds), bounds.len(), &mut rng, &mut rolls);
        assert!(rolls.iter().zip(&bounds).all(|(r, b)| r < b));
        let mut dealt = Vec::new();
        deal(50, 60, &mut rng, &mut dealt);
        dealt.sort_unstable();
        dealt.dedup();
        assert!(dealt.len() == 50 && dealt.iter().all(|&d| d < 60));
    }
}

mod circle_real_parts {
    use num_complex::Complex64;
    use rustymath::{
        Asinh, Atan, Cos, Cosh, FUSED, RealAcos, RealAcosh, RealAsin, RealAtanh, RealSqrt1mx2, RealSqrtm1mx2, RealSqrtx2m1, Sin, Sinh, Sqrt1px2, Tan, Tanh,
        facts::{Formula, formula_at}, recipe::NativeOps
    };

    /// `k`, the real part of a code of `○`, at real arguments inside and outside its real domain: the real part of its complex form there, and a slope that matches a central difference away from ±1.
    fn check<K: Formula<1>>(k: K, name: &str) {
        for x in [-3.0, -1.5, -0.5, 0.0, 0.3, 0.9, 1.5, 4.0] {
            let (real, complex) = (formula_at(&k, [x]), k.complex(&NativeOps::<FUSED>::DEFAULT, [Complex64::new(x, 0.0)]).unwrap().re);
            assert!((real - complex).abs() <= 1e-14 * real.abs().max(1.0), "{name}({x}): {real} against the complex form's {complex}");
            let h = 1e-6;
            let difference = (formula_at(&k, [x + h]) - formula_at(&k, [x - h])) / (2.0 * h);
            let slope = k.emit_partials(&NativeOps::<FUSED>::DEFAULT, [x], real, [true])[0].unwrap();
            assert!((slope - difference).abs() <= 1e-6 * difference.abs().max(1.0), "{name}'s slope at {x}: {slope} against {difference}");
        }
    }

    #[test]
    fn real_parts() {
        check(RealSqrt1mx2, "RealSqrt1mx2");
        check(RealSqrtx2m1, "RealSqrtx2m1");
        check(RealAsin, "RealAsin");
        check(RealAcos, "RealAcos");
        check(RealAcosh, "RealAcosh");
        check(RealAtanh, "RealAtanh");
        check(RealSqrtm1mx2(false), "RealSqrtm1mx2(false)");
        check(RealSqrtm1mx2(true), "RealSqrtm1mx2(true)");
        check(Sin, "Sin");
        check(Cos, "Cos");
        check(Tan, "Tan");
        check(Sqrt1px2, "Sqrt1px2");
        check(Sinh, "Sinh");
        check(Cosh, "Cosh");
        check(Tanh, "Tanh");
        check(Atan, "Atan");
        check(Asinh, "Asinh");
    }
}
