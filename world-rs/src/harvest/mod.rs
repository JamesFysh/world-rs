use crate::constants::{K_CEIL_F0, K_FLOOR_F0};

/// Allocation budget for one `harvest()` call: at most `MAX_HARVEST_CELLS`
/// `width × frames` f64 cells (≈512MB for the candidate/score matrices)
/// and at most `MAX_HARVEST_FRAMES` frames. Plans beyond this fail with
/// [`HarvestError::TooManyFrames`] before allocating.
const MAX_HARVEST_CELLS: u64 = 64_000_000;
const MAX_HARVEST_FRAMES: usize = 8_000_000;

/// Worst-case refine-stage caps for the up-front `ExceedsRefineBudget`
/// precheck. Mirrors `refine::MAX_REFINE_BASE_TIME` / `refine::MAX_REFINE_FFT`
/// (refine.rs:16-17, unchanged); the values must stay in sync — the per-frame
/// bails in `refine::get_refined_f0` remain the enforcement point for direct
/// internal callers.
const MAX_REFINE_BASE_TIME: usize = 1_000_000;
const MAX_REFINE_FFT: usize = 1 << 20;

mod candidates;
mod general;
mod postprocess;
mod refine;

#[derive(Debug, Clone, PartialEq)]
pub struct HarvestOption {
    pub f0_floor: f64,
    pub f0_ceil: f64,
    pub frame_period: f64,
}

pub fn initialize_harvest_option() -> HarvestOption {
    HarvestOption {
        f0_floor: K_FLOOR_F0,
        f0_ceil: K_CEIL_F0,
        frame_period: 5.0,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum HarvestError {
    EmptyInput,
    NonPositiveSampleRate {
        fs: f64,
    },
    NonPositiveFramePeriod {
        frame_period: f64,
    },
    InvalidF0Range,
    NonFiniteInput,
    TooShortInput,
    /// The frame plan (`width × frames`) exceeds the allocation budget
    /// (`MAX_HARVEST_CELLS`) or `frames` exceeds `MAX_HARVEST_FRAMES`.
    /// Rejects degenerate plans before any frame-major buffer is allocated.
    TooManyFrames {
        width: usize,
        frames: usize,
    },
    /// The worst-case refine-stage plan exceeds the per-frame refine budget
    /// (half-window cap `1e7`, FFT exponent cap `30`,
    /// `MAX_REFINE_BASE_TIME` / `MAX_REFINE_FFT`) or drives the FFT exponent
    /// outside `[0, 30]`. Rejects such plans before running the pipeline
    /// (HARVEST-03); C++ `GetRefinedF0` (harvest.cpp:598-608) has no caps and
    /// the Rust per-frame bails previously zeroed candidates silently.
    ExceedsRefineBudget {
        fs: f64,
        f0_floor: f64,
    },
}

impl std::fmt::Display for HarvestError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HarvestError::EmptyInput => write!(f, "input signal is empty"),
            HarvestError::NonPositiveSampleRate { fs } => {
                write!(f, "sample rate must be positive, got {fs}")
            }
            HarvestError::NonPositiveFramePeriod { frame_period } => {
                write!(f, "frame period must be positive, got {frame_period}")
            }
            HarvestError::InvalidF0Range => write!(f, "invalid f0 range"),
            HarvestError::NonFiniteInput => write!(f, "input contains non-finite samples"),
            HarvestError::TooShortInput => write!(f, "input too short for one frame"),
            HarvestError::TooManyFrames { width, frames } => write!(
                f,
                "frame plan too large: {width} candidates × {frames} frames exceeds budget"
            ),
            HarvestError::ExceedsRefineBudget { fs, f0_floor } => write!(
                f,
                "refine plan too large: fs {fs} with f0_floor {f0_floor} exceeds the per-frame refine budget"
            ),
        }
    }
}

impl std::error::Error for HarvestError {}

#[derive(Debug, Clone, PartialEq)]
pub struct HarvestResult {
    pub f0: Vec<f64>,
    pub temporal_positions: Vec<f64>,
}

pub fn get_samples_for_harvest(fs: f64, x_length: usize, frame_period: f64) -> usize {
    if !fs.is_finite() || fs <= 0.0 || !frame_period.is_finite() || frame_period <= 0.0 {
        return 0;
    }
    let v = 1000.0 * x_length as f64 / fs / frame_period;
    if !v.is_finite() {
        return 0;
    }
    let n = v as usize;
    n.saturating_add(1)
}

pub fn harvest(x: &[f64], fs: f64, option: &HarvestOption) -> Result<HarvestResult, HarvestError> {
    if x.is_empty() {
        return Err(HarvestError::EmptyInput);
    }
    if !fs.is_finite() || fs <= 0.0 {
        return Err(HarvestError::NonPositiveSampleRate { fs });
    }
    if !option.frame_period.is_finite() || option.frame_period <= 0.0 {
        return Err(HarvestError::NonPositiveFramePeriod {
            frame_period: option.frame_period,
        });
    }
    if !option.f0_floor.is_finite()
        || !option.f0_ceil.is_finite()
        || option.f0_floor <= 0.0
        || option.f0_ceil <= option.f0_floor
    {
        return Err(HarvestError::InvalidF0Range);
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(HarvestError::NonFiniteInput);
    }
    let min_samples = (fs * option.frame_period / 1000.0).ceil() as usize;
    if x.len() < min_samples {
        return Err(HarvestError::TooShortInput);
    }

    let f0_length = get_samples_for_harvest(fs, x.len(), option.frame_period);
    // Allocation budget: mirror the `max_candidates` width computation in
    // `general::harvest_general_body` (channels from the f0 range,
    // `round(channels/10) * 7` candidates) and reject degenerate plans
    // (e.g. `frame_period → 0`, `f0_floor → 0`) before allocating.
    let log_ratio =
        ((option.f0_ceil * 1.1) / (option.f0_floor * 0.9)).ln() / std::f64::consts::LN_2;
    let channels = 1_usize.saturating_add((log_ratio * 40.0).floor() as usize);
    let width = ((channels as f64 / 10.0).round() as usize).saturating_mul(7);
    if f0_length > MAX_HARVEST_FRAMES
        || (width as u128) * (f0_length as u128) > MAX_HARVEST_CELLS as u128
    {
        return Err(HarvestError::TooManyFrames {
            width,
            frames: f0_length,
        });
    }
    // HARVEST-03: up-front refine-budget rejection (after `TooManyFrames` so
    // existing budget errors keep precedence). The per-frame caps in
    // `refine::get_refined_f0` used to zero candidates silently past the caps
    // (half-window > 1e7, FFT exponent outside [0, 30], base time >
    // `MAX_REFINE_BASE_TIME`, FFT > `MAX_REFINE_FFT`); C++ `GetRefinedF0` has
    // no caps at all. Plans that are certain to hit a cap are rejected here
    // with a typed error; the per-frame bails stay as unreachable backstops.
    //
    // Same expressions as the bail sites, but with CONSERVATIVE inputs: the
    // post-decimation `actual_fs`, mirroring `general::harvest_general_body`
    // (decimation ratio = `clamp(matlab_round(fs / 8000), 1, 12)`) — raw `fs`
    // would overestimate up to 12× and falsely reject inputs that are
    // feasible after decimation — and the minimum candidate divisor
    // `0.9 * f0_floor`. Rationale for 0.9: nonzero raw candidates are gated
    // into [f0_floor, f0_ceil], and section means average in-section values
    // only, so means are ≥ f0_floor for rectangular candidate arrays; the
    // defensive `.get().unwrap_or(0.0)` fallbacks in the sub2 path could
    // dilute a mean below it in degenerate shapes, and the 0.9 margin
    // (matching the adjusted floor already used for the channel grid)
    // absorbs that. It over-rejects only a thin band of C++-computable
    // inputs near the caps — the safe direction for a DoS guard.
    //
    // All comparisons happen in f64 before any integer cast (inf-safe:
    // `inf > 1e7` is true), and `exponent > 30` is tested before the shift
    // `1 << exponent`, which would overflow first.
    let dimension_ratio = crate::matlab::matlab_round(fs / 8000.0) as i32;
    let decimation_ratio = dimension_ratio.clamp(1, 12) as f64;
    let actual_fs = fs / decimation_ratio;
    let half_window_length = 1.5 * actual_fs / (0.9 * option.f0_floor) + 1.0;
    let base_time_len = 2.0 * half_window_length + 1.0;
    let exponent = 2.0 + base_time_len.log2().floor();
    if half_window_length > 1e7
        || exponent > 30.0
        || exponent < 0.0
        || base_time_len > MAX_REFINE_BASE_TIME as f64
        || (1usize << exponent as u32) > MAX_REFINE_FFT
    {
        return Err(HarvestError::ExceedsRefineBudget {
            fs,
            f0_floor: option.f0_floor,
        });
    }
    let mut f0 = vec![0.0f64; f0_length];
    let mut temporal_positions = vec![0.0f64; f0_length];

    if (option.frame_period - 1.0).abs() < 1e-12 {
        general::harvest_general_body(
            x,
            fs,
            option.frame_period,
            option.f0_floor,
            option.f0_ceil,
            &mut temporal_positions,
            &mut f0,
        );
    } else {
        let basic_len = get_samples_for_harvest(fs, x.len(), 1.0);
        let mut basic_f0 = vec![0.0f64; basic_len];
        let mut basic_tpos = vec![0.0f64; basic_len];
        general::harvest_general_body(
            x,
            fs,
            1.0,
            option.f0_floor,
            option.f0_ceil,
            &mut basic_tpos,
            &mut basic_f0,
        );
        for i in 0..f0_length {
            temporal_positions[i] = i as f64 * option.frame_period / 1000.0;
            let tpos_ms = temporal_positions[i] * 1000.0;
            let idx = crate::matlab::matlab_round(tpos_ms) as usize;
            let idx_clamped = idx.min(basic_len.saturating_sub(1));
            f0[i] = basic_f0[idx_clamped];
        }
    }

    Ok(HarvestResult {
        f0,
        temporal_positions,
    })
}
