//! Forward-mode dual numbers for compact-model Jacobians.
//!
//! A [`Dual<K>`] carries a value and its gradient with respect to `K`
//! independent variables. A device written once in terms of `Dual` yields its
//! exact (to rounding) partial derivatives with no hand-derived or
//! finite-difference Jacobian -- the same job a Verilog-A compiler's symbolic
//! differentiation does. Everything is stack-allocated and `Copy`, so the
//! compiler unrolls the gradient loops for small `K`.

use std::ops::{Add, Div, Mul, Neg, Sub};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dual<const K: usize> {
    pub v: f64,
    pub d: [f64; K],
}

impl<const K: usize> Dual<K> {
    /// A constant (zero gradient).
    #[inline]
    pub fn constant(v: f64) -> Self {
        Self { v, d: [0.0; K] }
    }

    /// Independent variable `index` with value `v`.
    #[inline]
    pub fn variable(v: f64, index: usize) -> Self {
        let mut d = [0.0; K];
        d[index] = 1.0;
        Self { v, d }
    }

    /// `f(self)` given `f(v)` and `f'(v)`.
    #[inline]
    fn chain(self, value: f64, slope: f64) -> Self {
        let mut d = self.d;
        for x in &mut d {
            *x *= slope;
        }
        Self { v: value, d }
    }

    #[inline]
    pub fn exp(self) -> Self {
        let e = self.v.exp();
        self.chain(e, e)
    }

    #[inline]
    pub fn ln_1p(self) -> Self {
        self.chain(self.v.ln_1p(), 1.0 / (1.0 + self.v))
    }

    #[inline]
    pub fn atan(self) -> Self {
        self.chain(self.v.atan(), 1.0 / (1.0 + self.v * self.v))
    }

    #[inline]
    pub fn abs(self) -> Self {
        if self.v < 0.0 { -self } else { self }
    }

    #[inline]
    pub fn powi2(self) -> Self {
        self.chain(self.v * self.v, 2.0 * self.v)
    }

    /// `self^exponent` for a constant exponent > 1 (slope `e * x^e / x`, zero
    /// at `x == 0`).
    #[inline]
    pub fn powf(self, exponent: f64) -> Self {
        let p = self.v.powf(exponent);
        let slope = if self.v != 0.0 {
            exponent * p / self.v
        } else {
            0.0
        };
        self.chain(p, slope)
    }

    /// `ln(1 + e^x)`, overflow-safe for large `|x|`.
    #[inline]
    pub fn softplus(self) -> Self {
        let x = self.v;
        let (value, slope) = if x > 0.0 {
            let z = (-x).exp();
            (x + z.ln_1p(), 1.0 / (1.0 + z))
        } else {
            let z = x.exp();
            (z.ln_1p(), z / (1.0 + z))
        };
        self.chain(value, slope)
    }
}

impl<const K: usize> Add for Dual<K> {
    type Output = Self;
    #[inline]
    fn add(mut self, rhs: Self) -> Self {
        self.v += rhs.v;
        for (a, b) in self.d.iter_mut().zip(rhs.d) {
            *a += b;
        }
        self
    }
}

impl<const K: usize> Sub for Dual<K> {
    type Output = Self;
    #[inline]
    fn sub(mut self, rhs: Self) -> Self {
        self.v -= rhs.v;
        for (a, b) in self.d.iter_mut().zip(rhs.d) {
            *a -= b;
        }
        self
    }
}

impl<const K: usize> Mul for Dual<K> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let mut d = [0.0; K];
        for (k, out) in d.iter_mut().enumerate() {
            *out = self.d[k] * rhs.v + self.v * rhs.d[k];
        }
        Self {
            v: self.v * rhs.v,
            d,
        }
    }
}

impl<const K: usize> Div for Dual<K> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        let inv = 1.0 / rhs.v;
        let v = self.v * inv;
        let mut d = [0.0; K];
        for (k, out) in d.iter_mut().enumerate() {
            *out = (self.d[k] - v * rhs.d[k]) * inv;
        }
        Self { v, d }
    }
}

impl<const K: usize> Neg for Dual<K> {
    type Output = Self;
    #[inline]
    fn neg(mut self) -> Self {
        self.v = -self.v;
        for x in &mut self.d {
            *x = -*x;
        }
        self
    }
}

impl<const K: usize> Add<f64> for Dual<K> {
    type Output = Self;
    #[inline]
    fn add(mut self, rhs: f64) -> Self {
        self.v += rhs;
        self
    }
}

impl<const K: usize> Sub<f64> for Dual<K> {
    type Output = Self;
    #[inline]
    fn sub(mut self, rhs: f64) -> Self {
        self.v -= rhs;
        self
    }
}

impl<const K: usize> Mul<f64> for Dual<K> {
    type Output = Self;
    #[inline]
    fn mul(mut self, rhs: f64) -> Self {
        self.v *= rhs;
        for x in &mut self.d {
            *x *= rhs;
        }
        self
    }
}

impl<const K: usize> Div<f64> for Dual<K> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: f64) -> Self {
        self * (1.0 / rhs)
    }
}

impl<const K: usize> Mul<Dual<K>> for f64 {
    type Output = Dual<K>;
    #[inline]
    fn mul(self, rhs: Dual<K>) -> Dual<K> {
        rhs * self
    }
}

impl<const K: usize> Sub<Dual<K>> for f64 {
    type Output = Dual<K>;
    #[inline]
    fn sub(self, rhs: Dual<K>) -> Dual<K> {
        -rhs + self
    }
}

impl<const K: usize> Add<Dual<K>> for f64 {
    type Output = Dual<K>;
    #[inline]
    fn add(self, rhs: Dual<K>) -> Dual<K> {
        rhs + self
    }
}

impl<const K: usize> Div<Dual<K>> for f64 {
    type Output = Dual<K>;
    #[inline]
    fn div(self, rhs: Dual<K>) -> Dual<K> {
        let v = self / rhs.v;
        rhs.chain(v, -v / rhs.v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fd(f: impl Fn(f64) -> f64, x: f64) -> f64 {
        let h = 1e-6 * x.abs().max(1.0);
        (f(x + h) - f(x - h)) / (2.0 * h)
    }

    type Case = (fn(Dual<1>) -> Dual<1>, fn(f64) -> f64);

    #[test]
    fn elementary_slopes_match_central_differences() {
        for &x in &[-3.0, -0.4, 0.3, 2.5] {
            let d = |f: fn(Dual<1>) -> Dual<1>| f(Dual::variable(x, 0)).d[0];
            let cases: [Case; 5] = [
                (|a| a.exp(), |a| a.exp()),
                (|a| a.atan(), |a| a.atan()),
                (
                    |a| a.softplus(),
                    |a| {
                        if a > 0.0 {
                            a + (-a).exp().ln_1p()
                        } else {
                            a.exp().ln_1p()
                        }
                    },
                ),
                (|a| (a * a + 1.0) / (a - 7.0), |a| (a * a + 1.0) / (a - 7.0)),
                (
                    |a| (a.abs() + 0.5).powf(2.07),
                    |a| (a.abs() + 0.5).powf(2.07),
                ),
            ];
            for (dual, plain) in cases {
                let got = d(dual);
                let want = fd(plain, x);
                assert!(
                    (got - want).abs() <= 1e-6 * want.abs().max(1.0),
                    "{got} vs {want} at {x}"
                );
            }
        }
    }
}
