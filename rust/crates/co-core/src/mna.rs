//! MNA terminals and the element stamps Newton applies to a
//! [`LinearSystem`].

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Term {
    pub kind: i64,
    pub reference: usize,
    pub value: f64,
}

impl Term {
    pub fn resolve(self, state: &[f64], inputs: &[f64]) -> Option<f64> {
        match self.kind {
            0 => state.get(self.reference).copied(),
            1 => inputs.get(self.reference).copied(),
            _ => Some(self.value),
        }
    }

    /// Validate a compiled terminal before it reaches an indexing hot path.
    pub fn is_valid(self, state_size: usize, allow_input: bool) -> bool {
        match self.kind {
            0 => self.reference < state_size,
            1 => allow_input,
            2 => true,
            _ => false,
        }
    }
}

use crate::linalg::LinearSystem;

impl LinearSystem {
    #[allow(clippy::too_many_arguments)]
    pub fn stamp_resistor(
        &mut self,
        state: &[f64],
        inputs: &[f64],
        a: Term,
        b: Term,
        ai: Option<usize>,
        bi: Option<usize>,
        conductance: f64,
    ) -> bool {
        let Some(va) = a.resolve(state, inputs) else {
            return false;
        };
        let Some(vb) = b.resolve(state, inputs) else {
            return false;
        };
        let current = (va - vb) * conductance;
        if let Some(row) = ai {
            self.residual[row] -= current;
            self.add_jacobian(row, row, -conductance);
            if let Some(col) = bi {
                self.add_jacobian(row, col, conductance);
            }
        }
        if let Some(row) = bi {
            self.residual[row] += current;
            self.add_jacobian(row, row, -conductance);
            if let Some(col) = ai {
                self.add_jacobian(row, col, conductance);
            }
        }
        true
    }

    pub fn stamp_current_source(&mut self, pi: Option<usize>, qi: Option<usize>, value: f64) {
        if let Some(row) = pi {
            self.residual[row] -= value;
        }
        if let Some(row) = qi {
            self.residual[row] += value;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn stamp_voltage_source(
        &mut self,
        state: &[f64],
        inputs: &[f64],
        a: Term,
        b: Term,
        pi: Option<usize>,
        qi: Option<usize>,
        branch: usize,
        emf: f64,
    ) -> bool {
        let Some(va) = a.resolve(state, inputs) else {
            return false;
        };
        let Some(vb) = b.resolve(state, inputs) else {
            return false;
        };
        let branch_current = state[branch];
        if let Some(row) = pi {
            self.residual[row] -= branch_current;
            self.add_jacobian(row, branch, -1.0);
            self.add_jacobian(branch, row, 1.0);
        }
        if let Some(row) = qi {
            self.residual[row] += branch_current;
            self.add_jacobian(row, branch, 1.0);
            self.add_jacobian(branch, row, -1.0);
        }
        self.residual[branch] = va - vb - emf;
        true
    }
}
