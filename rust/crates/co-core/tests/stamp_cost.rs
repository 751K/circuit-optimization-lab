//! Where does a stamp pass actually spend its time?
//!
//! A Newton iteration stamps ~16 entries per device. With ~5k devices that is
//! ~79k `add()` calls, each a binary search inside its column. This measures
//! that against the same writes through precomputed slot indices — the
//! "matrix pointer" setup a SPICE-family simulator does once and reuses.
use co_core::linalg::sparse::{SparseJacobian, SymbolicAnalysis};
use std::time::Instant;

#[test]
fn stamp_pass_cost_search_versus_precomputed_slots() {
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
    let mut vals = Vec::with_capacity(nnz);
    for line in lines {
        let mut it = line.split_whitespace();
        let r: usize = it.next().unwrap().parse().unwrap();
        let c: usize = it.next().unwrap().parse().unwrap();
        let v: f64 = it.next().unwrap().parse().unwrap();
        coords.push((r, c));
        vals.push(v);
    }

    // A stamp pass touches each entry several times (a device contributes to
    // entries its neighbours also touch); 3x approximates that traffic.
    let mut pass: Vec<(usize, usize, f64)> = Vec::with_capacity(nnz * 3);
    for rep in 0..3 {
        for (&(r, c), &v) in coords.iter().zip(&vals) {
            pass.push((r, c, v * (1.0 + rep as f64)));
        }
    }
    println!("n={n} nnz={nnz} stamps/pass={}", pass.len());

    let analysis = SymbolicAnalysis::analyse(n, &coords);

    // (a) through the public API: binary search per stamp
    let mut jac = SparseJacobian::new(n);
    for &(r, c, v) in &pass {
        jac.add(r, c, v);
    } // learn the pattern
    let mut rhs = vec![1.0; n];
    jac.solve_neg_rhs(&mut rhs, 0.1);
    let t0 = Instant::now();
    let reps = 50;
    for _ in 0..reps {
        jac.clear();
        for &(r, c, v) in &pass {
            jac.add(r, c, v);
        }
    }
    let searched = t0.elapsed() / reps;

    // (b) slots resolved once, then straight indexed accumulation
    let slots: Vec<usize> = pass
        .iter()
        .map(|&(r, c, _)| analysis.pattern.find(r, c).unwrap())
        .collect();
    let mut values = vec![0.0f64; analysis.pattern.nnz()];
    let t1 = Instant::now();
    for _ in 0..reps {
        values.fill(0.0);
        for (&slot, &(_, _, v)) in slots.iter().zip(&pass) {
            values[slot] += v;
        }
    }
    let direct = t1.elapsed() / reps;

    println!("stamp pass, binary search : {searched:?}");
    println!("stamp pass, precomputed   : {direct:?}");
    println!(
        "ratio: {:.1}x",
        searched.as_secs_f64() / direct.as_secs_f64()
    );
}
