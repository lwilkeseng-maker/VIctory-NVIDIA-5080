//! The console's legacy multiply (`v_mul_legacy_f32`, `v_mac_legacy_f32`, `v_mad_legacy_f32`:
//! 0 × anything = +0, a subnormal factor counting as 0), spelled out as the console computes
//! it (moved here from `lower.rs`, which is near the repository's file size limit). With
//! [`crate::emit::float_folds`] a square is written without the zero rule, which cannot change
//! it. The maximum, minimum and median (`lower/minmax.rs`) take the folds' other two cases.
//! `VICTORY_LEGACY_MUL=fast` ([`crate::emit::LegacyMul::Fast`]) writes them as the host's
//! product with one compare and a select that make a zero or NaN product +0 (a NaN
//! multiply-add the addend): about half the spelled-out form's cost on the RTX 5080. Only
//! where neither factor can be a NaN the program's own arithmetic makes ([`Fast`]): the
//! console keeps such a NaN, and the title's clamps after it lean on that.
//! `VICTORY_FLOAT_LOOSE`'s legacy bit ([`crate::emit::float_loose`]) writes, before either
//! form, the host's product where the rule can change only the sign of a zero, and one test
//! of the factor that matters where only one can ([`Lower::legacy_known`]).

use super::{Bin, Fields, Inst, Lower, V, Val, host_rdna, pred};
use crate::emit::LegacyMul;
use crate::emit::bitcode::class::Class;

/// What `VICTORY_FLOAT_LOOSE`'s legacy bit makes of a legacy product's factors
/// ([`Lower::legacy_known`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Known {
    /// The host's product: the zero rule can change only a zero (its sign, or a subnormal
    /// factor the host keeps).
    Product,
    /// Only this factor can be the zero that meets an infinity or a NaN: it alone is tested.
    Finite(V),
    /// With [`crate::emit::rdna::ZERO_SIGN`]: either factor may be the console's zero; the
    /// smaller magnitude of the two is tested.
    Either(V, V),
    /// The form `VICTORY_LEGACY_MUL` picks.
    Not,
}

/// Which form `VICTORY_LEGACY_MUL=fast` gives a legacy product ([`Lower::fast_factors`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Fast {
    /// One factor is a normal constant (no zero, finite): the host's product, a zero of it +0.
    ByNormal,
    /// Neither factor can be a NaN: the fast form.
    NoNan,
    /// The other factor may be a NaN, which the console keeps beside a factor that is no
    /// zero and the fast form would make +0, but this one is a number and finite: only its
    /// zero is tested (as cheap as the fast form, and the console's product).
    Finite(V),
    /// A factor may be a NaN and neither is surely finite: the spelled-out form.
    Exact,
}

impl Lower<'_> {
    /// The fast form a legacy product of `a` and `b` can take and still give the console's
    /// value (but the sign of a zero, and a subnormal factor where the host keeps one): the
    /// console keeps a NaN factor's NaN beside a factor that is no zero, which the fast
    /// form's one compare (`UEQ` with 0) would make +0. The title's `pow(x, 4.2)` of a
    /// negative `x` is `exp(4.2 * log(x))`, a NaN that a clamp after it makes 0; made +0 it
    /// gave `exp(0) = 1` (grey speckles on a ped's white T-shirt, dusty hair: the ped pixel
    /// programs' detail blend, 2026-11-30). See [`crate::emit::bitcode`]'s `class`.
    ///
    /// Also what the product (plus `addend`) may be, as the console computes it: a NaN only
    /// of a NaN factor (or addend, or opposite infinities), which every form here gives too.
    pub(super) fn fast_factors(&self, a: V, b: V, addend: Option<V>) -> (Fast, Class) {
        // What comes into a join of the console program, where every value is lowered.
        let joins = |v: V| -> Option<Vec<V>> {
            let &(_, b, i) = self.data_phis.iter().find(|p| p.0 == v)?;
            let args = &self.x.p.blocks[b].phis[i].args;
            args.iter()
                .map(|a| match self.vals.get(a) {
                    Some(&Val::I32(x)) => Some(x),
                    _ => None,
                })
                .collect()
        };
        let (x, y) = (self.s.m.float_class(a, &joins), self.s.m.float_class(b, &joins));
        let inf = x.inf || y.inf;
        let class = match addend {
            None => Class { nan: x.nan || y.nan, inf, neg: a != b && (x.neg || y.neg) },
            Some(c) => {
                let z = self.s.m.float_class(c, &joins);
                Class { nan: x.nan || y.nan || z.nan || inf && z.inf, inf: inf || z.inf, neg: a != b || z.neg }
            }
        };
        let normal = |x: V| self.s.m.float_k(x).is_some_and(|k| k.is_finite() && k.abs() >= f32::MIN_POSITIVE);
        let finite = |c: Class| !c.nan && !c.inf;
        let form = if normal(a) || normal(b) {
            Fast::ByNormal
        } else if !x.nan && !y.nan {
            Fast::NoNan
        } else if finite(x) {
            Fast::Finite(a)
        } else if finite(y) {
            Fast::Finite(b)
        } else {
            Fast::Exact
        };
        (form, class)
    }

    /// With `VICTORY_FLOAT_LOOSE`'s legacy bit (on a host that is not RDNA, whose own form
    /// comes first): where the console's zero rule (a zero or subnormal factor makes the
    /// product +0, whatever the other is) can change only a zero: its sign, or a subnormal
    /// factor the host keeps (the RTX 5080 in a multiply by -1). That is a product of one value by
    /// itself (exact: a zero squares to +0), of two factors that are numbers and not
    /// infinities whatever the program reads (`bounded`: then a zero factor makes the host's
    /// product a zero too), or by a constant that is a normal number (never a zero, and
    /// finite, so the other factor's infinity or NaN is the console's product too). Where one
    /// factor is finite, only it can be the zero beside an infinity or NaN: the other one's
    /// zero makes the host's product a zero as well.
    pub(super) fn legacy_known(&self, a: V, b: V) -> Known {
        if host_rdna() & crate::emit::rdna::LEGACY != 0 || crate::emit::float_loose() & crate::emit::rdna::LEGACY == 0 {
            return Known::Not;
        }
        let normal = |x: V| self.s.m.float_k(x).is_some_and(|k| k.is_finite() && k.abs() >= f32::MIN_POSITIVE);
        if a == b {
            return Known::Product;
        }
        // (`ZERO_SIGN`: the zero's sign the console's too; after foxhound `03ab7396`.)
        if crate::emit::float_loose() & crate::emit::rdna::ZERO_SIGN != 0 {
            return match (normal(a), normal(b)) {
                (true, true) => Known::Product,
                (true, false) => Known::Finite(b),
                (false, true) => Known::Finite(a),
                (false, false) => Known::Either(a, b),
            };
        }
        if normal(a) || normal(b) {
            return Known::Product;
        }
        match (self.s.m.bounded(a, 12).is_some(), self.s.m.bounded(b, 12).is_some()) {
            (true, true) => Known::Product,
            (true, false) => Known::Finite(a),
            (false, true) => Known::Finite(b),
            (false, false) => Known::Not,
        }
    }

    /// Whether `x` is a zero or subnormal (`|x| < least normal`), as the console counts a
    /// factor of the legacy rule.
    fn below_normal(&mut self, x: V) -> V {
        if let Some(k) = self.s.m.float_k(x) {
            return self.s.m.bool(k.abs() < f32::MIN_POSITIVE);
        }
        let least = self.s.m.f32(f32::MIN_POSITIVE.to_bits());
        let abs = self.unary(6, x);
        self.s.m.cmp(self.cur, pred::OLT, abs, least)
    }

    /// [`Known::Either`]: whether either factor is below the least normal in magnitude, asked of
    /// the smaller magnitude of the two. FMin of a NaN and a number is the number, so a NaN beside a
    /// zero is a zero factor (the console's +0), two NaNs none (a NaN product, as the console's).
    fn either_below_normal(&mut self, a: V, b: V) -> V {
        let least = self.s.m.f32(f32::MIN_POSITIVE.to_bits());
        let (a, b) = (self.unary(6, a), self.unary(6, b));
        let smaller = self.binary(36, a, b);
        self.s.m.cmp(self.cur, pred::OLT, smaller, least)
    }

    /// Whether a legacy product's factors have one below the least normal in magnitude,
    /// tested on the smaller magnitude of the two ([`LegacyMul::ExactCheap`], measured only). FMin of
    /// a NaN and a number is the number, so this is the spelled-out test's answer for every
    /// pair: a NaN beside a zero is a zero factor, two NaNs none.
    #[cfg(test)]
    fn legacy_zero_factor(&mut self, a: V, b: V) -> V {
        let c = self.cur;
        let least = self.s.m.f32(f32::MIN_POSITIVE.to_bits());
        let small = |k: Option<f32>| k.is_some_and(|k| k.abs() < f32::MIN_POSITIVE);
        let (fa, fb) = (self.s.m.float_k(a), self.s.m.float_k(b));
        let smaller = match (fa, fb) {
            _ if small(fa) || small(fb) => return self.s.m.bool(true),
            (Some(_), Some(_)) => return self.s.m.bool(false),
            (Some(_), None) => self.unary(6, b),
            (None, Some(_)) => self.unary(6, a),
            (None, None) => {
                let (a, b) = (self.unary(6, a), self.unary(6, b));
                self.binary(36, a, b)
            }
        };
        self.s.m.cmp(c, pred::OLT, smaller, least)
    }

    /// With `float_folds`: whether the two factors of a legacy multiply (or multiply-add) are
    /// one value with the same modifiers, so that the legacy rule cannot change the product:
    /// a zero or subnormal factor squares to +0 (below half the least subnormal, whatever
    /// the host does with subnormals), and adds +0 to the addend, which leaves it as `+0 + c`
    /// does; an infinity or NaN squares as itself.
    pub(super) fn same_factors(&self, inst: &Inst) -> bool {
        let Fields::Valu(v) = &inst.fields else {
            return false;
        };
        crate::emit::float_folds()
            && self.src0.is_none()
            && v.src.len() >= 2
            && v.src[0] == v.src[1]
            && v.abs & 1 == v.abs >> 1 & 1
            && v.neg & 1 == v.neg >> 1 & 1
            && Self::sdwa_src(inst, 0).is_none()
            && Self::sdwa_src(inst, 1).is_none()
    }

    /// `0 × anything = 0`, as in D3D9.
    pub(super) fn legacy_mul(&mut self, a: V, b: V) -> V {
        let c = self.cur;
        if host_rdna() & crate::emit::rdna::LEGACY != 0 {
            let m = self.s.m.bin(c, Bin::Mul, a, b);
            let zero = self.s.m.f32(0);
            // A product is not 0 only where one factor is 0 and the other an
            // infinity or no number: never of a value with itself, nor of two
            // finite ones, and only where the finite one of two is 0.
            let (fa, fb) = (self.s.m.bounded(a, 12).is_some(), self.s.m.bounded(b, 12).is_some());
            let not_zero = |l: &Self, x: V| l.s.m.float_k(x).is_some_and(|k| k != 0.0 && k.is_finite());
            if a == b || fa && fb || not_zero(self, a) || not_zero(self, b) {
                return m;
            }
            let asked = match (fa, fb) {
                (true, _) => a,
                (_, true) => b,
                _ => {
                    let (a, b) = (self.unary(6, a), self.unary(6, b));
                    self.binary(36, a, b)
                }
            };
            let z = self.s.m.cmp(c, pred::OEQ, asked, zero);
            return self.s.m.select(c, z, zero, m);
        }
        let m = self.s.m.bin(c, Bin::Mul, a, b);
        let zero = self.s.m.f32(0);
        match self.legacy_known(a, b) {
            Known::Product => return m,
            Known::Finite(x) => {
                let z = self.below_normal(x);
                return self.s.m.select(c, z, zero, m);
            }
            Known::Either(x, y) => {
                let z = self.either_below_normal(x, y);
                return self.s.m.select(c, z, zero, m);
            }
            Known::Not => {}
        }
        // (what the fast form found the product may be, for its readers)
        let mut noted = None;
        match crate::emit::legacy_mul_form() {
            LegacyMul::Exact => {}
            #[cfg(test)]
            LegacyMul::ExactCheap => {
                let z = self.legacy_zero_factor(a, b);
                return self.s.m.select(c, z, zero, m);
            }
            LegacyMul::Fast => {
                let (form, class) = self.fast_factors(a, b, None);
                let z = match form {
                    // By a normal constant: no 0 x inf, so a NaN product is the console's NaN;
                    // a zero one is +0.
                    Fast::ByNormal => Some(self.s.m.cmp(c, pred::OEQ, m, zero)),
                    // A zero product (of either sign) or none (0 x inf: neither factor is a
                    // NaN) is +0.
                    Fast::NoNan => Some(self.s.m.cmp(c, pred::UEQ, m, zero)),
                    // Only the finite factor can be the zero beside an infinity or a NaN: the
                    // other one's zero makes the host's product a zero as well.
                    Fast::Finite(x) => Some(self.below_normal(x)),
                    // A factor that may be a NaN beside one that may be an infinity: as the
                    // console computes it, below.
                    Fast::Exact => None,
                };
                if let Some(z) = z {
                    let r = self.s.m.select(c, z, zero, m);
                    self.s.m.note_class(r, class);
                    return r;
                }
                noted = Some(class);
            }
            #[cfg(test)]
            LegacyMul::FastNan => {
                let nan = self.s.m.cmp(c, pred::UNO, m, m);
                let r = self.s.m.select(c, nan, zero, m);
                return self.s.m.bin(c, Bin::Add, r, zero);
            }
        }
        // The console flushes subnormal f32 sources, so a subnormal factor counts
        // as zero for the legacy zero rule as well (`|x| < f32::MIN_POSITIVE`).
        let least = self.s.m.f32(f32::MIN_POSITIVE.to_bits());
        let flushed = |l: &mut Self, x: V| match l.s.m.float_k(x) {
            Some(k) => l.s.m.bool(k.abs() < f32::MIN_POSITIVE),
            None => {
                let abs = l.unary(6, x);
                l.s.m.cmp(c, pred::OLT, abs, least)
            }
        };
        let (az, bz) = (flushed(self, a), flushed(self, b));
        let z = self.s.m.bin(c, Bin::Or, az, bz);
        let r = self.s.m.select(c, z, zero, m);
        if let Some(class) = noted {
            self.s.m.note_class(r, class);
        }
        r
    }

    /// A legacy multiply-add as the console's processor runs it (there the
    /// encoding is `v_fma_legacy_f32`): one fused operation where the host
    /// fuses (asked for, not promised), and the legacy rule that a zero
    /// factor makes the product +0 whatever the other factor is. The
    /// console flushes subnormal f32 sources, so a subnormal factor counts
    /// as zero for the rule (a subnormal times an infinity gave an infinity
    /// here: black cores in bright reflections). After fxceless PR #1026
    /// (f6a09d3b) and VIctory-DXR ce9c8118; the rest of a flush (a
    /// subnormal addend or product) is left to the host as elsewhere.
    pub(super) fn legacy_fmad(&mut self, a: V, b: V, c: V) -> V {
        let cur = self.cur;
        if host_rdna() & crate::emit::rdna::LEGACY != 0 {
            let m = self.legacy_mul(a, b);
            return self.s.m.bin(cur, Bin::Add, m, c);
        }
        let fused = self.fmad(a, b, c);
        let zero = self.s.m.f32(0);
        match self.legacy_known(a, b) {
            Known::Product => return fused,
            Known::Finite(x) => {
                let z = self.below_normal(x);
                // +0 + c, so the sign of a zero addend follows the addition.
                let addend = self.s.m.bin(cur, Bin::Add, zero, c);
                return self.s.m.select(cur, z, addend, fused);
            }
            Known::Either(x, y) => {
                let z = self.either_below_normal(x, y);
                let addend = self.s.m.bin(cur, Bin::Add, zero, c);
                return self.s.m.select(cur, z, addend, fused);
            }
            Known::Not => {}
        }
        let mut noted = None;
        match crate::emit::legacy_mul_form() {
            LegacyMul::Exact => {}
            #[cfg(test)]
            LegacyMul::ExactCheap => {
                let z = self.legacy_zero_factor(a, b);
                let addend = self.s.m.bin(cur, Bin::Add, zero, c);
                return self.s.m.select(cur, z, addend, fused);
            }
            // (`FastNan` is a multiply's form only)
            #[cfg(test)]
            LegacyMul::FastNan => {}
            LegacyMul::Fast => {
                let (form, class) = self.fast_factors(a, b, Some(c));
                let r = match form {
                    // By a normal constant: the host's multiply-add (a zero factor adds a zero
                    // of either sign, which is the console's `+0 + c` but for a -0 addend's
                    // sign).
                    Fast::ByNormal => Some(fused),
                    // A multiply-add that is not a number where none of its inputs is one is
                    // 0 x inf plus the addend: the addend.
                    Fast::NoNan => {
                        let nan = self.s.m.cmp(cur, pred::UNO, fused, fused);
                        Some(self.s.m.select(cur, nan, c, fused))
                    }
                    // Only the finite factor's zero needs the test (+0 + c, so the sign of a
                    // zero addend follows the addition).
                    Fast::Finite(x) => {
                        let z = self.below_normal(x);
                        let addend = self.s.m.bin(cur, Bin::Add, zero, c);
                        Some(self.s.m.select(cur, z, addend, fused))
                    }
                    Fast::Exact => None,
                };
                if let Some(r) = r {
                    self.s.m.note_class(r, class);
                    return r;
                }
                noted = Some(class);
            }
        }
        let least = self.s.m.f32(f32::MIN_POSITIVE.to_bits());
        let flushed = |l: &mut Self, x: V| match l.s.m.float_k(x) {
            Some(k) => l.s.m.bool(k.abs() < f32::MIN_POSITIVE),
            None => {
                let m = l.unary(6, x);
                l.s.m.cmp(cur, pred::OLT, m, least)
            }
        };
        let (az, bz) = (flushed(self, a), flushed(self, b));
        let z = self.s.m.bin(cur, Bin::Or, az, bz);
        // +0 + c, so the sign of a zero addend follows the addition.
        let addend = self.s.m.bin(cur, Bin::Add, zero, c);
        let r = self.s.m.select(cur, z, addend, fused);
        if let Some(class) = noted {
            self.s.m.note_class(r, class);
        }
        r
    }
}
