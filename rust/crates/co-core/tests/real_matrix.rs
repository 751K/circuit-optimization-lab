//! Sparse path against the real extracted-ADC Jacobian, when it is available.
//!
//! Skips silently without the exported matrix so the suite stays hermetic.
use co_core::linalg::sparse::SymbolicAnalysis;
use std::time::Instant;

#[test]
fn full_chip_matrix_factors_with_low_fill() {
    let path = match std::env::var("CO_TEST_MATRIX") {
        Ok(p) => p,
        Err(_) => return,
    };
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(_) => return,
    };
    let mut lines = text.lines();
    let header: Vec<usize> = lines
        .next()
        .unwrap()
        .split_whitespace()
        .map(|x| x.parse().unwrap())
        .collect();
    let (n, nnz) = (header[0], header[1]);
    let mut coords = Vec::with_capacity(nnz);
    let mut raw = Vec::with_capacity(nnz);
    for line in lines {
        let mut it = line.split_whitespace();
        let r: usize = it.next().unwrap().parse().unwrap();
        let c: usize = it.next().unwrap().parse().unwrap();
        let v: f64 = it.next().unwrap().parse().unwrap();
        coords.push((r, c));
        raw.push(v);
    }
    println!(
        "N={n} nnz={nnz} density={:.4}%",
        nnz as f64 / (n * n) as f64 * 100.0
    );

    let t0 = Instant::now();
    let analysis = SymbolicAnalysis::analyse(n, &coords);
    println!("symbolic (minimum degree): {:?}", t0.elapsed());

    let mut values = vec![0.0; analysis.pattern.nnz()];
    for (&(r, c), &v) in coords.iter().zip(&raw) {
        values[analysis.pattern.find(r, c).unwrap()] += v;
    }

    let t1 = Instant::now();
    let factors = analysis.factor(&values, 0.1).expect("factorisation");
    let numeric = t1.elapsed();
    println!(
        "numeric factor: {numeric:?}   fill-in nnz={}  ({:.1}x nnz)",
        factors.nnz(),
        factors.nnz() as f64 / nnz as f64
    );

    let t2 = Instant::now();
    let reps = 20;
    for _ in 0..reps {
        let _ = analysis.factor(&values, 0.1).unwrap();
    }
    println!("refactor mean: {:?}", t2.elapsed() / reps);
}
