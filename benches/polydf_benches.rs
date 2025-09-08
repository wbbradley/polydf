// Copyright (c) 2025 William Bradley
use criterion::{Criterion, black_box, criterion_group, criterion_main};
use nalgebra::vector;
use polydf::{NearestOptions, distance_to_curve, within_threshold};

fn circle(t: f32) -> nalgebra::Vector2<f32> {
    vector![t.cos(), t.sin()]
}
fn circle_d(t: f32) -> nalgebra::Vector2<f32> {
    vector![-t.sin(), t.cos()]
}

fn bench_distance_curve(c: &mut Criterion) {
    let opts = NearestOptions {
        samples: 64,
        ..Default::default()
    };
    let range = 0.0..=2.0 * std::f32::consts::PI;

    // Points near the circle (radius ~1 with small perturbations)
    let mut pts = Vec::with_capacity(512);
    for i in 0..512 {
        let theta = (i as f32) * 2.0 * std::f32::consts::PI / 512.0;
        let r = 1.0 + ((i % 7) as f32 - 3.0) * 0.01; // small variation around 1.0
        pts.push(vector![r * theta.cos(), r * theta.sin()]);
    }

    c.bench_function("distance_to_curve/circle/near", |b| {
        b.iter(|| {
            let mut acc = 0.0_f32;
            for p in &pts {
                let d = distance_to_curve(*p, circle, range.clone(), opts);
                acc += d;
            }
            black_box(acc)
        })
    });
}

fn bench_within_threshold(c: &mut Criterion) {
    let opts = NearestOptions {
        samples: 64,
        ..Default::default()
    };
    let range = 0.0..=2.0 * std::f32::consts::PI;
    let threshold = 0.1_f32;

    // Far points (expect early-out when L bound is provided)
    let mut pts_far = Vec::with_capacity(256);
    for i in 0..256 {
        let theta = (i as f32) * 2.0 * std::f32::consts::PI / 256.0;
        let r = 2.0 + (i as f32) * 0.0; // exactly radius 2
        pts_far.push(vector![r * theta.cos(), r * theta.sin()]);
    }

    c.bench_function("within_threshold/circle/early_out_L=1", |b| {
        b.iter(|| {
            let mut count = 0u32;
            for p in &pts_far {
                if within_threshold(*p, circle, range.clone(), threshold, Some(1.0), opts) {
                    count += 1;
                }
            }
            black_box(count)
        })
    });

    c.bench_function("within_threshold/circle/no_bound", |b| {
        b.iter(|| {
            let mut count = 0u32;
            for p in &pts_far {
                if within_threshold(*p, circle, range.clone(), threshold, None, opts) {
                    count += 1;
                }
            }
            black_box(count)
        })
    });
}

criterion_group!(benches, bench_distance_curve, bench_within_threshold);
criterion_main!(benches);
