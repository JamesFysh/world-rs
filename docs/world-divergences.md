# WORLD divergences from C++

Rule: **C++ behaviour is authoritative.** Where Python/Java disagree with
C++, the port follows C++. All deviations below are intentional and locked.

## Intended API deviations
- `dio()` returns intermediate `f0Candidates`/`f0Scores` (C++ does not;
  accepted for diagnostics).
- `get_y_length()` public helper (C++ callers compute inline).
- Constant-AP convenience default 0.5 (full AP matrix retained).

## Intended safety deviations (typed `Result` where C++ is UB/silent)
- DIO zero-fills `f0` when `f0_length <= voice_range_minimum` (C++ leaves
  the buffer unwritten); full validation set (`dio()`): empty/non-finite
  input, non-positive/non-finite `fs` (plus a truncated-`i32` zero check),
  non-positive/non-finite `frame_period`, bad f0 range,
  `f0_floor < max(1e-6, fs/1e7)` (`F0FloorTooLow` — sub-1 Hz floors are
  accepted when `fs` is small), bad `channels_in_octave` (non-finite, ≤ 0,
  or > 64), NaN `allowed_range`, too-short input, and the `TooManyFrames`
  plan budget over the unclamped C++ band count. Degenerate frame plans
  (`get_samples_for_dio → 0` for degenerate `fs`/`frame_period`) and
  degenerate zero-crossing lengths (`y_length < 2`): counts forced to 0 and
  the engine returns 0 (C++ runs empty loops → 0 intervals → all-unvoiced;
  dio.cpp:357-393,424-434 — the 1-int heap underflow is not reproduced).
  Same guard serves Harvest's candidate path.
- CheapTrick rejects bad `fft_size` / non-finite `f0` (C++ would OOM/OOB).
  `fft_size` is additionally rejected when smaller than the unvoiced-
  fallback window `2·round(1.5·fs/500)+1` (checked before the f0-finiteness
  check); C++ heap-overflows there (cheaptrick.cpp:127). Full error set:
  empty/non-finite input, non-positive `fs`, f0/temporal-position length
  mismatch, `InvalidFftSize` (accepted: even powers of two in `[4, 2^20]`,
  plus the fft-vs-fs coupling above), non-finite `f0`.
- StoneMask validates `fs`/`f0` finiteness and length agreement, rejects
  `x_length > x.len()`, and returns an all-unvoiced `Ok` contour for
  `x_length == 0` — a chosen convention (no samples → no pitch evidence),
  not C++ behaviour (C++ reads `x[-1]`: pure UB). Accepted `fs` is finite
  `fs ∈ [1, 1e9]` (1e9 inclusive); refine plans past the per-frame budget
  (`base_time > 1e6`, `fft > 2^20`) silently return 0.0 per frame
  (C++ `GetRefinedF0` has no caps).
- Harvest refine budget: the per-frame caps in `get_refined_f0`
  (half-window `1e7`, FFT exponent `[0, 30]`, `MAX_REFINE_BASE_TIME` = 1e6,
  `MAX_REFINE_FFT` = 2^20) used to silently zero candidates past the caps
  (C++ `GetRefinedF0` has no caps); `harvest()` now rejects such plans up
  front with `HarvestError::ExceedsRefineBudget`, computed conservatively at
  the post-decimation `actual_fs` with divisor `0.9 · f0_floor` (over-rejects
  only a thin band of C++-computable inputs near the caps — the safe
  direction); the per-frame bails remain as unreachable backstops.
  Full error set: empty/non-finite input, non-positive `fs`/`frame_period`,
  bad f0 range, too-short input, `TooManyFrames` plan budget, then
  `ExceedsRefineBudget` (precedence in that order).
- Synthesis validates `fs`/`frame_period_ms`, bounds `y_length`, and
  rejects an inter-pulse noise window larger than `fft_size`
  (`NoiseExceedsFftSize`) instead of writing past the FFT buffer as C++
  does (synthesis.cpp:22-25); the check is on `synthesis()` only — direct
  internal-helper calls remain out of contract. `f0_length == 0` is rejected
  (length 1 takes a constant-continuation path where C++ under-reads
  `coarse_*[-1]`); power-of-two `fft_size` in `[2, 2^20]` plus `sp`/`ap`
  row/bin shapes are validated (C++ validates nothing — non-pow2 runs Ooura
  garbage, mismatched rows OOB-read); the `interp1` endpoint clamps are
  provably dead defensive branches at this call site.
- D4C LoveTrain: `power_spectrum` zero-initialized, `boundary2` clamped
  to `fft_size-1` (C++ reads uninitialized memory for `fs < 15800` —
  bit-parity holds at exactly 15800 — and OOB-writes iff
  `boundary2 ≥ fft_size`, i.e. `ceil(7900·fft_size/fs) ≥ fft_size`, e.g.
  fs = 7905 at `fft_size` 1024). `fs` here is the truncated `i32`
  (`d4c/mod.rs:133`), and the OOB threshold moves with `fft_size`.
- D4C guards divisions C++ leaves unguarded (centroid static-delay
  denominator and spectrum total, LoveTrain power ratio, window weighting
  coefficient) and validates the full input suite (empty/non-finite input,
  non-finite or < 1000 Hz `fs`, empty/mismatched `temporal_positions`/`f0`,
  non-positive or > 2^20 `fft_size`, non-finite `threshold`).
- `SynthesisRealtime` out of scope (prototype — see enumerated divergences
  below; latent UB; no consumer). Behavioural divergences vs offline
  `Synthesis` (`synthesisrealtime.cpp` vs `synthesis.cpp`):
  D1 — no fractional-time-shift: pulse positions integer-rounded
  (`matlab_round`), offline applies per-pulse sub-sample phase rotation;
  D2 — DC removal re-implemented (self-admitted in header): first half
  zeroed, second half corrected with a half-length Hann window vs offline's
  full-length-window correction of both halves;
  D3 — no lowest-f0 unvoiced clamp (`fs/fft_size + 1` Hz): only exact
  `f0 == 0.0` is unvoiced, so absurd-but-nonzero f0 synthesizes voiced;
  D4 — chunked/streamed time base: per-`AddParameters` interpolation grid
  with handoff left-context and no right-end extrapolation, endless
  `buffer_size`-sample-block output — result depends on chunk partitioning;
  D5 — aperiodic safeguard asymmetry: realtime adds `+ kMySafeGuardMinimum`
  inside the voiced-branch log, offline does not;
  D6 — frame lookup: unclamped linear ring-buffer entry search vs offline's
  clamped indices (structurally different boundary behaviour).
  (D7, arguably a corollary of D4: per-synthesizer persistent PRNG stream
  reseeded only on Refresh/Initialize vs offline's fresh reseed per
  `Synthesis()` call, so output additionally depends on chunk timing.)
  Latent hazards: OOB `[-1]` slot read on lookup miss, cross-slot
  stale/uninit deref, NULL `pulse_locations_index` deref, "no next pulse →
  0 → NaN/livelock", caller-pointer lifetime footgun, samples-vs-seconds
  cleanup no-op. No in-library or harness consumers (upstream `test/` only);
  no Rust counterpart.
- `Codec` out of scope: the 5-symbol coder/decoder API
  (`GetNumberOfAperiodicities`, `CodeAperiodicity`, `DecodeAperiodicity`,
  `CodeSpectralEnvelope`, `DecodeSpectralEnvelope` —
  `codec.h:23,38,53,69,86`) is unported (leaf module; upstream use is
  `examples/codec_test` only); file I/O (`tools/audioio.h`,
  `tools/parameterio.h`) is the caller's responsibility.
- `get_suitable_fft_size` is the integer-exact next power of two (bit trick)
  vs C++ `log`/`pow` float (`common.cpp:51-54`): differs at 0 (C++ `log(0)`
  is UB, Rust returns 1); Rust overshifts for `sample ≥ 2⁶³` (debug panic /
  release wrap) — unreachable from any allocated buffer length.
- `nuttall_window` with `y_length < 2` is a defensive early-return,
  reachable on exotic band plans (e.g. DIO with high `f0_ceil`/low `fs`:
  top-band `half = round(fs/boundary/2) = 0` → zero-length window —
  validation and budget both pass) — degenerate but safe.
- MATLAB helpers: `fast_fftfilt`/`matlab_std` are dead code in C++ (no
  callers outside `matlabfunctions.cpp`) and are not ported; `interp1`
  endpoint clamps and the `histc` trailing-bin fill replace C++ OOB reads
  with endpoint values (`matlab/mod.rs:88-99`,
  `synthesis/mod.rs:742-750`, `matlab/mod.rs:56-61`).

## Accepted tolerance divergences (not bugs)
- FFT backend Route A (`rustfft`/`realfft`); comparison is F0 RMSE < 1 Hz
  + V/U pattern match, SP correlation > 0.99, PSNR > 40 dB.
- c2c conjugation convention and unnormalized inverses reproduced exactly;
  explicit `÷ fft_size` at call sites.
- FFT backend Route A, input-buffer lifetimes: C++ `fft_execute` copies
  caller buffers into plan-owned scratch (caller data survives); the Rust
  `realfft` wrappers use the input buffer as scratch (contents are garbage
  after the call). Safe at all current call sites (d4c clone-and-restore
  `d4c/centroid.rs:46-59`, harvest y-snapshot `harvest/general.rs:95-107`,
  all others refill before reuse) — future ports must not re-read an input
  buffer after `forward()`/`inverse()`. Drift risk: synthesis's duplicate
  `ForwardRealFFT::forward` (`synthesis/mod.rs:284-290`) carries no aliasing
  warning while `fft/mod.rs:202-210` does.
- CheapTrick above-Nyquist `f0` tail: the smoothing/DC-correction windows are
  clamped to their Nyquist-derived bounds (C++ sizes them from `f0`
  unboundedly and reads OOB — UB); pathological inputs only, DIO-sourced
  `f0` never reaches the band.
- Resample output-length `round(n·to/from)` vs `round(n·L/M)`: spaced
  formula-agreement sweep of 1..=1e6 + 1e7 spots (length agreement only,
  incl. 160/147), no output-equivalence fuzz. Length-guard asymmetry is
  intentional: batch returns empty past 1e8, `PolyphaseStream::write`
  returns `Err(StreamTooLong)`, wasm returns `Err(JsValue)`.
- Unvoiced-noise synthesis on silence fixtures: bounded non-zero max-abs
  (≈4.9e-2, PSNR ≈ 53 dB; gate PSNR ≥ 35 dB, max-abs ≤ 0.1) from
  floating-point pulse-boundary shifts — inherent to Route A tolerance.
- Harvest fixtures use harmonic content (`harm_100/200/500/700`,
  `harm_chirp`, `speech_like`, `noise`, `silence`): pure tones are
  untrackable by C++ Harvest, so parity RMSE < 1 Hz / voicing ≥ 99% is
  measured on this set.
- DIO onset voicing on an exactly-at-ceiling pure tone (`sine_800`
  fixture only, 800.0 Hz = `f0_ceil`): per-frame candidates straddle
  the `> f0_ceil` zeroing threshold; C++ and Rust each reshuffle onset
  flags under 1e-6 amplitude scaling, landing on different sides on a
  few frames (2/401 measured: frames 20–21). Rust reshuffles somewhat
  wider (up to 0–22 vs C++ 0–7 at 1.001×) — residual excess-sensitivity
  not pursued. Downstream phases inherit the flag split with locked
  values: CheapTrick max-abs 31.9676, synthesis max-abs 2.65433 /
  rel-err 0.800546 / PSNR 29.8261 (±0.5 dB band). Off-ceiling tones
  (790/799/801 Hz verified both sides) agree exactly. Reopen if: any
  voicing split appears on an off-ceiling tone, or the flag count on
  sine_800 exceeds 8 frames, or F0 values (not flags) diverge.
- DIO release-edge micro-diffs (`speech_silence` fixture): the final
  voiced frame before a silence gap may differ by ≤ 0.2 Hz (4/1001
  frames measured, max 0.167 Hz; voicing flags agree everywhere) from
  interpolated-candidate float noise. StoneMask may amplify a
  release-edge diff (4.9949 Hz observed once at frame 278 — Rust-side
  input fragility demonstrated; C++ stable across scales). Downstream
  envelope/synthesis track these frames only (synthesis max-abs
  0.0488628, PSNR 53.0317 dB on this fixture). Reopen if: any diff
  appears on a non-edge voiced frame, any voicing flag flips, or the
  count exceeds 8 frames.

## Visibility
- Support primitives (`decimate`, `interp1`) and FFT wrappers are
  crate-private (public in C++ headers, internal-only consumers);
  `interp1q` is `pub` (test-only), and the `FftComplex` type alias escapes
  via `world_rs::fft::FftComplex` and `world_rs::synthesis::FftComplex`
  while all FFT fns/structs remain `pub(crate)`.
- `no-panic` applies to top-level public entry points; internal helpers
  keep `debug_assert!` preconditions.
