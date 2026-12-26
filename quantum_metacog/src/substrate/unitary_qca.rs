use num_complex::Complex64;

/// Rotación unitaria exacta `R_x(theta) = exp(-i theta X / 2)`.
pub fn rx(theta: f64) -> [Complex64; 4] {
    let c = (0.5 * theta).cos();
    let s = (0.5 * theta).sin();
    [
        Complex64::new(c, 0.0),
        Complex64::new(0.0, -s),
        Complex64::new(0.0, -s),
        Complex64::new(c, 0.0),
    ]
}

/// Rotación unitaria exacta `R_y(theta) = exp(-i theta Y / 2)`.
pub fn ry(theta: f64) -> [Complex64; 4] {
    let c = (0.5 * theta).cos();
    let s = (0.5 * theta).sin();
    [
        Complex64::new(c, 0.0),
        Complex64::new(-s, 0.0),
        Complex64::new(s, 0.0),
        Complex64::new(c, 0.0),
    ]
}

/// Rotación unitaria exacta `R_z(phi) = exp(-i phi Z / 2)`.
pub fn rz(phi: f64) -> [Complex64; 4] {
    let half = 0.5 * phi;
    [
        Complex64::new(half.cos(), -half.sin()),
        Complex64::new(0.0, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(half.cos(), half.sin()),
    ]
}

/// Compuerta SWAP exacta para qubits (4x4).
pub fn swap_gate() -> [Complex64; 16] {
    let z = Complex64::new(0.0, 0.0);
    let o = Complex64::new(1.0, 0.0);
    [
        o, z, z, z, // |00>
        z, z, o, z, // |01> -> |10>
        z, o, z, z, // |10> -> |01>
        z, z, z, o, // |11>
    ]
}

/// Compuerta CNOT exacta para qubits (4x4).
pub fn cnot_gate() -> [Complex64; 16] {
    let z = Complex64::new(0.0, 0.0);
    let o = Complex64::new(1.0, 0.0);
    [
        o, z, z, z, // |00>
        z, o, z, z, // |01>
        z, z, z, o, // |10> -> |11>
        z, z, o, z, // |11> -> |10>
    ]
}

/// Compuerta unitaria exacta de dos qubits Heisenberg XXZ:
///   `U(theta, jz) = exp(-i * theta * (X⊗X + Y⊗Y + jz * Z⊗Z))`
/// Calculada en forma analítica cerrada -> `||U^† U - I||_F < 1e-15`.
pub fn heisenberg_xxz_gate(theta: f64, jz: f64) -> [Complex64; 16] {
    let e_zz = Complex64::from_polar(1.0, -theta * jz);
    let e_mid = Complex64::from_polar(1.0, theta * jz);
    let c = Complex64::new((2.0 * theta).cos(), 0.0);
    let is = Complex64::new(0.0, -(2.0 * theta).sin());
    let z = Complex64::new(0.0, 0.0);

    let diag = e_mid * c;
    let off = e_mid * is;
    [
        e_zz, z, z, z, //
        z, diag, off, z, //
        z, off, diag, z, //
        z, z, z, e_zz, //
    ]
}

/// Verifica la unitaridad `||U^† U - I||_F` para una matriz `dim x dim`.
pub fn unitarity_error(u: &[Complex64], dim: usize) -> f64 {
    let mut err2 = 0.0_f64;
    for i in 0..dim {
        for j in 0..dim {
            let mut acc = Complex64::new(0.0, 0.0);
            for k in 0..dim {
                acc += u[k * dim + i].conj() * u[k * dim + j];
            }
            let target = if i == j { 1.0 } else { 0.0 };
            let diff = acc - Complex64::new(target, 0.0);
            err2 += diff.norm_sqr();
        }
    }
    err2.sqrt()
}
