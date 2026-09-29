// Test target: unwrap/panic in setup and assertions is expected.
#![allow(clippy::unwrap_used)]
#![allow(clippy::panic)]

use world_rs::cheaptrick::{cheaptrick, initialize_cheaptrick_option};
use world_rs::d4c::{d4c, initialize_d4c_option};
use world_rs::dio::{dio, initialize_dio_option};
use world_rs::harvest::{harvest, initialize_harvest_option};
use world_rs::stonemask::stone_mask;

#[test]
fn dio_f0_floor_too_low_no_panic() {
    let x = vec![0.0; 16000];
    let mut opt = initialize_dio_option();
    opt.f0_floor = 1e-20;
    let res = dio(&x, 16000.0, &opt);
    assert!(res.is_err(), "dio should error on tiny f0_floor");
}

#[test]
fn dio_huge_channels_in_octave_no_panic() {
    let x = vec![0.0; 16000];
    let mut opt = initialize_dio_option();
    opt.channels_in_octave = 1e18;
    let res = dio(&x, 16000.0, &opt);
    assert!(res.is_err(), "dio should error on huge channels_in_octave");
}

#[test]
// FIX-02 / DIO-02 bounding gap: `f0_ceil / f0_floor` overflowing to infinity
// saturates the band-count cast to `usize::MAX`; the old `1 + cast` wrapped to
// 0 (debug: overflow panic), bypassing `TooManyFrames`, and the wrapped plan
// then indexed `boundary_f0_list[0]` on an empty list. The budget product uses
// `f0_length.max(1)` so even a zero-frame plan (`frame_period` subnormal) is
// rejected instead of allocating `vec![..; usize::MAX]`.
fn dio_band_count_ratio_overflow_rejected_no_panic() {
    let mut opt = initialize_dio_option();
    opt.f0_floor = 1e-6;
    opt.f0_ceil = f64::MAX;
    let res = dio(&[0.0; 1], 10.0, &opt);
    assert!(
        matches!(res, Err(world_rs::dio::DioError::TooManyFrames { .. })),
        "saturated band count must be rejected, got {res:?}"
    );
    let opt2 = world_rs::dio::DioOption {
        frame_period: f64::MIN_POSITIVE,
        ..opt
    };
    let res2 = dio(&[0.0; 1], 10.0, &opt2);
    assert!(
        matches!(res2, Err(world_rs::dio::DioError::TooManyFrames { .. })),
        "saturated band count with a zero-frame plan must be rejected, got {res2:?}"
    );
}

#[test]
fn dio_small_waveform_speed_gt_one_no_panic() {
    let x = vec![0.0; 8];
    let mut opt = initialize_dio_option();
    opt.speed = 2;
    let res = dio(&x, 16000.0, &opt);
    assert!(
        res.is_err() || res.is_ok(),
        "dio must not panic on tiny input"
    );
}

#[test]
fn cheaptrick_invalid_fft_size_no_panic() {
    let x = vec![0.0; 16000];
    let mut opt = initialize_cheaptrick_option(16000.0);
    opt.fft_size = 0;
    let res = cheaptrick(&x, 16000.0, &[0.0], &[0.0], &opt);
    assert!(res.is_err(), "cheaptrick should error on fft_size 0");
}

#[test]
fn cheaptrick_nonfinite_f0_no_panic() {
    let x = vec![0.0; 16000];
    let opt = initialize_cheaptrick_option(16000.0);
    let f0 = vec![f64::NAN];
    let res = cheaptrick(&x, 16000.0, &[0.0], &f0, &opt);
    assert!(res.is_err(), "cheaptrick should error on NaN f0");
}

#[test]
fn stone_mask_nonfinite_inputs_no_panic() {
    let x = vec![0.0; 16000];
    let f0 = vec![f64::NAN];
    let positions = vec![0.0];
    let res =
        std::panic::catch_unwind(|| stone_mask(&x, x.len(), f64::NAN, &positions, &f0, 1)).unwrap();
    assert!(
        res.is_err() || res.unwrap().iter().all(|v| v.is_finite()),
        "stone_mask must not panic on NaN"
    );
}

#[test]
fn cheaptrick_inf_f0_no_panic() {
    let x = vec![0.0; 16000];
    let opt = initialize_cheaptrick_option(16000.0);
    let f0 = vec![f64::INFINITY];
    let res = cheaptrick(&x, 16000.0, &[0.0], &f0, &opt);
    assert!(res.is_err(), "cheaptrick should error on inf f0");
}

#[test]
fn nan_property_no_nan_output() {
    let x: Vec<f64> = (0..16000).map(|i| (i as f64 * 0.001).sin()).collect();
    let opt = initialize_dio_option();
    let dio_res = dio(&x, 16000.0, &opt).expect("valid dio");
    let f0 = stone_mask(
        &x,
        x.len(),
        16000.0,
        &dio_res.temporal_positions,
        &dio_res.f0,
        dio_res.f0_length,
    )
    .unwrap();
    let ct_opt = initialize_cheaptrick_option(16000.0);
    let sp = cheaptrick(&x, 16000.0, &dio_res.temporal_positions, &f0, &ct_opt)
        .expect("valid cheaptrick");
    for row in sp {
        for v in row {
            assert!(v.is_finite(), "spectrogram contains non-finite");
        }
    }
}

#[test]
fn dio_degenerate_frame_period_rejected_before_alloc() {
    // OOM regression: `frame_period -> 0` plans ~1e15 frames; must fail with
    // TooManyFrames instead of attempting a multi-GB allocation.
    let x = vec![0.0; 16000];
    let mut opt = initialize_dio_option();
    opt.frame_period = 1e-12;
    let res = dio(&x, 16000.0, &opt);
    assert!(
        matches!(res, Err(world_rs::dio::DioError::TooManyFrames { .. })),
        "dio should reject degenerate frame plan, got {res:?}"
    );
}

#[test]
fn harvest_degenerate_frame_period_rejected_before_alloc() {
    let x = vec![0.0; 16000];
    let mut opt = initialize_harvest_option();
    opt.frame_period = 1e-12;
    let res = harvest(&x, 16000.0, &opt);
    assert!(
        matches!(
            res,
            Err(world_rs::harvest::HarvestError::TooManyFrames { .. })
        ),
        "harvest should reject degenerate frame plan, got {res:?}"
    );
}

#[test]
fn cheaptrick_giant_fft_size_rejected_before_alloc() {
    // OOM regression: uncapped `fft_size` scales FFT scratch + lifters.
    let x = vec![0.0; 16000];
    let mut opt = initialize_cheaptrick_option(16000.0);
    opt.fft_size = 1 << 21;
    let res = cheaptrick(&x, 16000.0, &[0.0], &[100.0], &opt);
    assert!(
        res.is_err(),
        "cheaptrick should reject giant fft_size, got {res:?}"
    );
}

#[test]
fn d4c_giant_fft_size_rejected_before_alloc() {
    let x = vec![0.0; 16000];
    let option = initialize_d4c_option();
    let res = d4c(&x, 16000.0, &[0.0], &[100.0], 1 << 21, &option);
    assert!(
        res.is_err(),
        "d4c should reject giant fft_size, got {res:?}"
    );
}

#[test]
fn d4c_degenerate_sample_rate_rejected_before_alloc() {
    // OOM regression (property-4ba1ff class): `fs = 1e308` saturates the
    // fs-derived `fft_size_d4c` cast to `usize::MAX`; `ForwardRealFFT::new`
    // would then attempt a tens-of-GB plan (39GB anon-rss observed).
    let x = vec![0.0; 256];
    let option = initialize_d4c_option();
    let res = d4c(&x, 1e308, &[0.0], &[100.0], 1024, &option);
    assert!(
        res.is_err(),
        "d4c should reject degenerate sample rate, got {res:?}"
    );
}

#[test]
fn stonemask_degenerate_fs_f0_ratio_returns_unvoiced() {
    // Review finding #1: `fs` near 1e9 with a low f0 planned ~600MB vecs
    // plus a 2^28 FFT per frame. Must return 0.0 (unvoiced) without a
    // multi-GB attempt.
    let x = vec![0.0; 256];
    let res = world_rs::stonemask::stone_mask(&x, x.len(), 1e9, &[0.0], &[40.0], 1);
    let refined = res.expect("stonemask should not error on degenerate ratio");
    assert_eq!(
        refined,
        vec![0.0],
        "degenerate plan should refine to unvoiced"
    );
}

#[test]
fn dc_correction_huge_f0_clamped_to_nyquist() {
    // Review finding #3: huge-but-finite f0 saturated the float->int cast
    // to `usize::MAX` and sized the fallback buffer accordingly.
    let input = vec![1.0; 513];
    let mut output = vec![0.0; 513];
    world_rs::common::dc_correction(&input, 1e308, 16000, 1024, &mut output);
    assert!(output.iter().all(|v| v.is_finite()));
}

#[test]
fn linear_smoothing_huge_width_clamped_to_nyquist() {
    let input = vec![1.0; 513];
    let mut output = vec![0.0; 513];
    world_rs::common::linear_smoothing(&input, 1e308, 16000, 1024, &mut output);
    assert!(output.iter().all(|v| v.is_finite()));
}

#[test]
fn harvest_degenerate_sample_rate_skips_refinement() {
    // Review finding: `harvest()` has no `fs` upper bound, so `fs ≈ 1e8`
    // planned ~160MB time vecs plus a 2^26 FFT per refine frame. The
    // per-frame budget must bail to unvoiced instead.
    //
    // FRAGILE (FIX-02 / HARVEST-03): this plan sits EXACTLY on the refine FFT
    // cap boundary for the new up-front precheck — defaults f0_floor = 71 →
    // conservative divisor 63.9 → hwl ≈ 195.6k (< 1e7), base ≈ 391k (< 1e6),
    // exponent = 2 + floor(log2(391240)) = 20, fft = 2^20 = MAX_REFINE_FFT
    // exactly; the strict `>` keeps it Ok. A future margin tweak (e.g. on the
    // 0.9 divisor) could flip it to Err. Flagged, not changed.
    let x = vec![0.1; 500_000];
    let mut opt = initialize_harvest_option();
    opt.frame_period = 5.0;
    let res = harvest(&x, 1e8, &opt);
    let r = res.expect("harvest should not error on degenerate rate");
    assert!(
        r.f0.iter().all(|&v| v == 0.0),
        "degenerate-rate frames should refine to unvoiced"
    );
}

#[test]
// FIX-02 / HARVEST-03: accepted options that are certain to hit the
// per-frame refine caps must fail loudly instead of silently zeroing every
// candidate. Pinned plan (frames are FEW by design — `get_samples_for_harvest`
// returns n+1 with n = 1000·x/fs/fp; do not enlarge x): speed =
// clamp(round(1e8/8000)) = 12, actual_fs ≈ 8.33e6, conservative divisor
// 0.9·20 = 18 → hwl ≈ 6.94e5, base ≈ 1.39M > MAX_REFINE_BASE_TIME = 1e6
// (exponent 22 → fft 2^22 > 2^20 rejects independently). The frame plan
// itself (width 161 × 2 frames = 322 cells) is far below TooManyFrames, so
// the refine-budget check is what fires.
fn harvest_refine_budget_exceeded_rejected() {
    let x = vec![0.0; 500_000];
    let mut opt = initialize_harvest_option();
    opt.f0_floor = 20.0;
    opt.f0_ceil = 800.0;
    opt.frame_period = 5.0;
    let res = harvest(&x, 1e8, &opt);
    assert!(
        matches!(
            res,
            Err(world_rs::harvest::HarvestError::ExceedsRefineBudget { .. })
        ),
        "harvest should reject over-budget refine plans, got {res:?}"
    );
}

#[test]
// FIX-02 / HARVEST-03 regression against over-strict rejection: the same
// shape just under the caps must still run. speed 12, actual_fs ≈ 8.33e5,
// divisor 0.9·70 = 63 → hwl ≈ 1.98e4, base ≈ 3.97e4 < 1e6, exponent 17,
// fft 131072 < 2^20; frame plan width 105 × 2 = 210 cells.
fn harvest_refine_budget_just_under_still_ok() {
    let x = vec![0.0; 50_000];
    let mut opt = initialize_harvest_option();
    opt.f0_floor = 70.0;
    opt.f0_ceil = 800.0;
    opt.frame_period = 5.0;
    let res = harvest(&x, 1e7, &opt);
    assert!(
        res.is_ok(),
        "just-under-budget plan must be accepted, got {res:?}"
    );
}

#[test]
// FIX-01 / DIO-01: speed 12 on an 8-sample waveform drives the
// zero-crossing engine length to 0 (`1 + 8/12`); the engine used to
// underflow `y_length - 1`. C++ (dio.cpp:357-393,424-434) practically
// yields 0 intervals -> all-unvoiced contour.
fn dio_degenerate_speed_no_panic() {
    let mut opt = initialize_dio_option();
    opt.frame_period = 1.0;
    opt.speed = 12;
    let res = dio(&[0.0; 8], 8000.0, &opt).expect("dio must not panic on degenerate speed");
    assert_eq!(res.f0.len(), res.f0_length);
    assert!(
        res.f0.iter().all(|&v| v == 0.0),
        "zero-crossing-free degenerate input should be all-unvoiced"
    );
}

#[test]
// FIX-01 / HARVEST-01: frame_period 0.1 ms on a 10-sample waveform drives
// the shared zero-crossing pass length to 0 via the same dio engine.
fn harvest_degenerate_frame_period_no_panic() {
    let mut opt = initialize_harvest_option();
    opt.frame_period = 0.1;
    let res = harvest(&[0.0; 10], 96000.0, &opt)
        .expect("harvest must not panic on degenerate frame period");
    assert_eq!(res.f0.len(), res.temporal_positions.len());
    assert!(res.f0.iter().all(|&v| v == 0.0));
}

#[test]
// FIX-01 / CHEAPTRICK-01: the unvoiced fallback (current_f0 = 500) needs
// 2*round(1.5*48000/500)+1 = 289 window samples but the buffers are
// fft_size = 256 long; used to panic in get_windowed_waveform.
fn cheaptrick_fft_too_small_for_default_f0_rejected() {
    let fs = 48000.0;
    let mut opt = initialize_cheaptrick_option(fs);
    opt.fft_size = 256;
    let x = vec![0.0; 2048];
    let tpos = vec![0.0, 0.005, 0.01];
    let f0 = vec![0.0, 0.0, 0.0];
    let err = cheaptrick(&x, fs, &tpos, &f0, &opt);
    assert!(matches!(
        err,
        Err(world_rs::cheaptrick::CheapTrickError::InvalidFftSize { fft_size: 256 })
    ));
}

#[test]
// FIX-01 / CHEAPTRICK-01 regression pair: the same fft_size with a voiced
// contour needs only 2*round(1.5*16000/200)+1 = 241 <= 256 window samples
// and must still succeed (pins against over-strict validation).
fn cheaptrick_voiced_window_within_fft_size_still_ok() {
    let fs = 16000.0;
    let mut opt = initialize_cheaptrick_option(fs);
    opt.fft_size = 256;
    let x: Vec<f64> = (0..4096)
        .map(|i| (2.0 * std::f64::consts::PI * 200.0 * i as f64 / fs).sin())
        .collect();
    let tpos: Vec<f64> = (0..64).map(|i| i as f64 * 0.005).collect();
    let f0 = vec![200.0; 64];
    let sp = cheaptrick(&x, fs, &tpos, &f0, &opt).expect("voiced 241-sample window must pass");
    assert_eq!(sp.len(), 64);
    assert_eq!(sp[0].len(), 129);
}

#[test]
// FIX-01 / CHEAPTRICK-01 follow-up (audit): beyond fs ~1.5e21 the guard's
// matlab_round saturates at i64::MAX; the doubling must saturate too or it
// panics in debug and wraps negative (guard passes) in release.
fn cheaptrick_astronomic_sample_rate_rejected() {
    let fs = 1e30;
    let mut opt = initialize_cheaptrick_option(fs);
    opt.fft_size = 256;
    let x = vec![0.0; 16];
    let err = cheaptrick(&x, fs, &[0.0], &[0.0], &opt);
    assert!(matches!(
        err,
        Err(world_rs::cheaptrick::CheapTrickError::InvalidFftSize { fft_size: 256 })
    ));
}
