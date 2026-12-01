//! What a float of the module may be, from how it was made: not a number, an
//! infinity, below zero ([`Class`]). `VICTORY_LEGACY_MUL=fast`
//! (`emit/float.rs`) writes the console's legacy multiply as the host's product
//! made +0 where it is a zero or not a number; that is the console's product
//! for every pair of factors but one with a NaN factor (and a factor that is
//! no zero beside it), where the console keeps the NaN. The title leans on
//! that NaN: `pow(x, 4.2)` of a negative `x` (the console's compiler writes
//! it `exp(4.2 * log(x))`, the multiply a legacy one) is a NaN that a clamp
//! after it makes 0, where the fast form gave `exp(0) = 1` (the ped pixel
//! programs' detail blend: grey speckles on a white T-shirt and dusty hair
//! with the fast form, 2026-11-30). The fast form now takes only factors
//! that cannot be a NaN here.
//!
//! The values the program reads (inputs, constant buffers, textures,
//! buffers, conversions of integers) count as numbers, finite: what the
//! title's own arithmetic makes of them is followed, through joins (the
//! lowering fills its joins' phis at the end: the caller names what comes
//! into one, and a join with a value not lowered yet, a loop's, counts as
//! anything). A product of two finite values counts as finite (an overflow
//! is left out). The lowering tells what its own forms give where the
//! instructions do not show it ([`Module::note_class`]: a legacy product is
//! a NaN only of a NaN factor).

use super::{Bin, Cast, Const, Module, Op, TypeDef, V};

/// What a float may be. The default: a finite number of either sign.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Class {
    /// It may be a NaN.
    pub nan: bool,
    /// It may be an infinity of either sign.
    pub inf: bool,
    /// It may be below zero (a -0 counts as none).
    pub neg: bool,
}

impl Class {
    /// Anything.
    const ANY: Class = Class { nan: true, inf: true, neg: true };
    /// A finite number of either sign, as a value the program reads.
    const READ: Class = Class { nan: false, inf: false, neg: true };
    /// A finite number that is not below zero.
    const UNSIGNED: Class = Class { nan: false, inf: false, neg: false };

    fn of_bits(bits: u32) -> Class {
        let x = f32::from_bits(bits);
        Class { nan: x.is_nan(), inf: x.is_infinite(), neg: x < 0.0 }
    }

    pub(crate) fn or(self, o: Class) -> Class {
        Class { nan: self.nan || o.nan, inf: self.inf || o.inf, neg: self.neg || o.neg }
    }
}

/// How deep a value's makers are followed: past it, anything.
const DEPTH: u32 = 64;

/// `dx.op` codes of reads: the value counts as a finite number.
fn is_read(code: u64) -> bool {
    matches!(
        code,
        // loadInput, cbufferLoad(Legacy), the samples, textureLoad, bufferLoad,
        // textureGather(Cmp), the evaluations of inputs, attributeAtVertex,
        // rawBufferLoad, the thread and group ids
        4 | 58 | 59 | 60..=66 | 68 | 73 | 74 | 87..=90 | 93..=96 | 137 | 139 | 140
    )
}

/// What comes into a join the lowering has not filled yet (the values, in no order), if
/// every one of them is lowered.
pub(crate) type Joins<'a> = &'a dyn Fn(V) -> Option<Vec<V>>;

impl Module {
    /// What the float `v` may be ([`Class`]).
    pub(crate) fn float_class(&self, v: V, joins: Joins) -> Class {
        self.class_of(v, DEPTH, false, joins)
    }

    /// The lowering's word for what its form `v` gives (where the instructions alone say
    /// less: a select that leaves out a NaN its condition tests for).
    pub(crate) fn note_class(&self, v: V, c: Class) {
        self.classes.borrow_mut().insert((v, false), c);
    }

    /// `v` as a float (`int`: the bits of an integer read as one). Each class found is
    /// kept: a value's maker does not change while the lowering runs, and a join's phi is
    /// anything until it is filled, so what is kept holds for the value once filled too.
    fn class_of(&self, v: V, depth: u32, int: bool, joins: Joins) -> Class {
        if let Some(&c) = self.classes.borrow().get(&(v, int)) {
            return c;
        }
        let Some(depth) = depth.checked_sub(1) else {
            return Class::ANY;
        };
        // (a value reached again through itself: anything)
        self.classes.borrow_mut().insert((v, int), Class::ANY);
        let c = self.class_here(v, depth, int, joins);
        self.classes.borrow_mut().insert((v, int), c);
        c
    }

    fn class_here(&self, v: V, depth: u32, int: bool, joins: Joins) -> Class {
        let mut of = |x: V, int: bool| self.class_of(x, depth, int, joins);
        match v {
            V::Const(i) => {
                return match &self.consts[i as usize].1 {
                    Const::Float(bits) => Class::of_bits(*bits),
                    Const::Int(x) => Class::of_bits(*x as u32),
                    _ => Class::ANY,
                };
            }
            V::Inst(_) => {}
            _ => return Class::ANY,
        }
        let V::Inst(i) = v else { return Class::ANY };
        let inst = &self.insts[i as usize];
        let float = matches!(self.types.get(inst.ty.0 as usize), Some(TypeDef::Float));
        match &inst.op {
            Op::Phi(incoming) if incoming.is_empty() => match joins(v) {
                Some(args) => args.iter().fold(Class::default(), |c, &x| c.or(of(x, int))),
                None => Class::ANY,
            },
            Op::Phi(incoming) => {
                let incoming = incoming.clone();
                incoming.iter().fold(Class::default(), |c, &(x, _)| c.or(of(x, int)))
            }
            Op::Select(_, a, b) => {
                let (a, b) = (*a, *b);
                of(a, int).or(of(b, int))
            }
            Op::Cast(Cast::Bitcast, x) => {
                let x = *x;
                let from_float = matches!(self.types.get(self.type_of(x).0 as usize), Some(TypeDef::Float));
                of(x, !from_float)
            }
            Op::Cast(Cast::UiToFp, _) => Class::UNSIGNED,
            Op::Cast(Cast::SiToFp, _) => Class::READ,
            Op::Cast(..) => Class::READ,
            Op::Extract(x, _) => match x {
                V::Inst(j) if matches!(self.insts[*j as usize].op, Op::Call(..)) => Class::READ,
                _ => Class::ANY,
            },
            // (memory the program writes: group-shared or its own arrays)
            Op::Load(_) | Op::VolatileLoad(_) => Class::ANY,
            Op::Bin(op, a, b) if float && !int => {
                let (op, a, b) = (*op, *a, *b);
                let (x, y) = (of(a, false), of(b, false));
                match op {
                    // 0 x inf
                    Bin::Mul => Class {
                        nan: x.nan || y.nan || x.inf || y.inf,
                        inf: x.inf || y.inf,
                        neg: a != b && (x.neg || y.neg),
                    },
                    // inf - inf
                    Bin::Add | Bin::Sub => Class {
                        nan: x.nan || y.nan || x.inf && y.inf,
                        inf: x.inf || y.inf,
                        neg: op == Bin::Sub || x.neg || y.neg,
                    },
                    // a quotient (`v_rcp_f32` is 1 / x): 0 / 0 and inf / inf
                    Bin::SDiv => {
                        let k = self.float_k(a).filter(|k| k.is_finite() && *k != 0.0);
                        Class {
                            nan: x.nan || y.nan || k.is_none(),
                            inf: true,
                            neg: x.neg || y.neg,
                        }
                    }
                    _ => Class::ANY,
                }
            }
            // The bits of an integer read as a float.
            Op::Bin(op, a, b) => {
                let (op, a, b) = (*op, *a, *b);
                let k = |x: V| self.int_k(x).filter(|(bits, _)| *bits == 32).map(|(_, k)| k as u32);
                match (op, k(a), k(b)) {
                    // A magnitude (and with 0x7FFFFFFF) or a sign set or flipped.
                    (Bin::And, _, Some(m)) | (Bin::And, Some(m), _) if m | 0x8000_0000 == 0xFFFF_FFFF => {
                        let x = of(if k(a).is_some() { b } else { a }, true);
                        Class { neg: x.neg && m & 0x8000_0000 != 0, ..x }
                    }
                    (Bin::Or | Bin::Xor, _, Some(0x8000_0000)) | (Bin::Or | Bin::Xor, Some(0x8000_0000), _) => {
                        let x = of(if k(a).is_some() { b } else { a }, true);
                        Class { neg: true, ..x }
                    }
                    // A copy of a sign or of bits from two values (`v_bfi_b32`).
                    (Bin::And | Bin::Or | Bin::Xor, None, None) => of(a, true).or(of(b, true)),
                    (Bin::And | Bin::Or | Bin::Xor, _, _) => Class::READ,
                    // (integer arithmetic: packed or counted numbers)
                    _ => Class::READ,
                }
            }
            Op::Call(_, args) => {
                let Some((_, code)) = args.first().and_then(|a| self.int_k(*a)) else {
                    return Class::ANY;
                };
                let args = args.clone();
                let arg = |n: usize| args.get(n).copied();
                if is_read(code) {
                    return Class::READ;
                }
                let one = |of: &mut dyn FnMut(V, bool) -> Class| arg(1).map_or(Class::ANY, |x| of(x, false));
                match code {
                    // FAbs
                    6 => Class { neg: false, ..one(&mut of) },
                    // Saturate
                    7 => Class::UNSIGNED,
                    // Cos, Sin, Frc: of an infinity, a NaN
                    12 | 13 | 22 => {
                        let x = one(&mut of);
                        Class { nan: x.nan || x.inf, inf: false, neg: code != 22 }
                    }
                    // Exp
                    21 => Class { nan: one(&mut of).nan, inf: true, neg: false },
                    // Log: of a negative, a NaN; of 0, -inf
                    23 => {
                        let x = one(&mut of);
                        Class { nan: x.nan || x.neg, inf: true, neg: true }
                    }
                    // Sqrt, Rsqrt
                    24 | 25 => {
                        let x = one(&mut of);
                        Class { nan: x.nan || x.neg, inf: x.inf || code == 25, neg: false }
                    }
                    // Round_ne, _ni, _pi, _z
                    26..=29 => one(&mut of),
                    // FMax, FMin: a NaN only of two
                    35 | 36 => {
                        let (Some(a), Some(b)) = (arg(1), arg(2)) else { return Class::ANY };
                        let (x, y) = (of(a, false), of(b, false));
                        let neg = if code == 35 {
                            (x.neg || x.nan) && (y.neg || y.nan)
                        } else {
                            x.neg || y.neg
                        };
                        Class { nan: x.nan && y.nan, inf: x.inf || y.inf, neg }
                    }
                    // FMad, Fma
                    46 | 47 => {
                        let (Some(a), Some(b), Some(c)) = (arg(1), arg(2), arg(3)) else {
                            return Class::ANY;
                        };
                        let (x, y, z) = (of(a, false), of(b, false), of(c, false));
                        let product_inf = x.inf || y.inf;
                        Class {
                            nan: x.nan || y.nan || z.nan || product_inf || z.inf && product_inf,
                            inf: product_inf || z.inf,
                            neg: a != b || z.neg,
                        }
                    }
                    // Another lane's value: WaveReadLaneAt, WaveReadLaneFirst,
                    // QuadReadLaneAt, QuadOp
                    117 | 118 | 122 | 123 => one(&mut of),
                    // LegacyF16ToF32: a half the program read, a number (an infinity too
                    // where it is a float the program made, narrowed: LegacyF32ToF16)
                    131 => match arg(1) {
                        Some(V::Inst(j)) => match &self.insts[j as usize].op {
                            Op::Call(_, inner) if inner.first().and_then(|a| self.int_k(*a)).is_some_and(|k| k.1 == 130) => {
                                let made = inner.get(1).copied();
                                Class { inf: true, ..made.map_or(Class::ANY, |y| of(y, false)) }
                            }
                            _ => Class::READ,
                        },
                        _ => Class::READ,
                    },
                    _ => Class::ANY,
                }
            }
            _ => Class::ANY,
        }
    }
}
