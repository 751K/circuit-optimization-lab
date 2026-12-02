//! The arithmetic a factorisation needs from a matrix entry.

use num_complex::Complex64;

/// A matrix entry: real `f64` for the Newton Jacobians, complex for the
/// frequency-domain `G + jωC` systems.
///
/// For `f64` every method is the primitive operation it names, so the real
/// path computes exactly what it would without the abstraction.
pub trait Scalar:
    Copy
    + Default
    + std::fmt::Debug
    + Send
    + Sync
    + std::ops::Add<Output = Self>
    + std::ops::Sub<Output = Self>
    + std::ops::Mul<Output = Self>
    + std::ops::Div<Output = Self>
    + std::ops::AddAssign
    + std::ops::SubAssign
    + std::iter::Sum<Self>
{
    /// Size used to choose a pivot, scale a row and bound an error.
    fn magnitude(self) -> f64;
    fn is_zero(self) -> bool;
    fn is_finite(self) -> bool;
    fn negated(self) -> Self;
    /// Multiply by a real factor.
    fn scaled(self, factor: f64) -> Self;
}

impl Scalar for f64 {
    #[inline]
    fn magnitude(self) -> f64 {
        self.abs()
    }
    #[inline]
    fn is_zero(self) -> bool {
        self == 0.0
    }
    #[inline]
    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }
    #[inline]
    fn negated(self) -> Self {
        -self
    }
    #[inline]
    fn scaled(self, factor: f64) -> Self {
        self * factor
    }
}

impl Scalar for Complex64 {
    /// `|re| + |im|`, the size LAPACK's complex LU pivots on too: within a
    /// factor of sqrt(2) of the modulus and free of the square root.
    #[inline]
    fn magnitude(self) -> f64 {
        self.re.abs() + self.im.abs()
    }
    #[inline]
    fn is_zero(self) -> bool {
        self.re == 0.0 && self.im == 0.0
    }
    #[inline]
    fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
    #[inline]
    fn negated(self) -> Self {
        Complex64::new(-self.re, -self.im)
    }
    #[inline]
    fn scaled(self, factor: f64) -> Self {
        Complex64::new(self.re * factor, self.im * factor)
    }
}
