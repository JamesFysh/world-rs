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
  the buffer unwritten); rejects `f0_floor < 1 Hz`, bad
  `channels_in_octave`, NaN `allowed_range`, too-short input. Degenerate
  zero-crossing lengths (`y_length < 2`): counts forced to 0 and the
  engine returns 0 (C++ runs empty loops → 0 intervals → all-unvoiced;
  dio.cpp:357-393,424-434 — the 1-int heap underflow is not reproduced).
  Same guard serves Harvest's candidate path.
- CheapTrick rejects bad `fft_size` / non-finite `f0` (C++ would OOM/OOB).
  `fft_size` is additionally rejected when smaller than the unvoiced-
  fallback window `2·round(1.5·fs/500)+1` (checked before the f0-finiteness
  check); C++ heap-overflows there (cheaptrick.cpp:127).
- StoneMask validates `fs`/`f0` finiteness and length agreement, rejects
  `x_length > x.len()`, and returns an all-unvoiced `Ok` contour for
  `x_length == 0` — a chosen convention (no samples → no pitch evidence),
  not C++ behaviour (C++ reads `x[-1]`: pure UB).
- Harvest refine budget: the per-frame caps in `get_refined_f0`
  (half-window `1e7`, FFT exponent `[0, 30]`, `MAX_REFINE_BASE_TIME` = 1e6,
  `MAX_REFINE_FFT` = 2^20) used to silently zero candidates past the caps
  (C++ `GetRefinedF0` has no caps); `harvest()` now rejects such plans up
  front with `HarvestError::ExceedsRefineBudget`, computed conservatively at
  the post-decimation `actual_fs` with divisor `0.9 · f0_floor` (over-rejects
  only a thin band of C++-computable inputs near the caps — the safe
  direction); the per-frame bails remain as unreachable backstops.
- Synthesis validates `fs`/`frame_period_ms`, bounds `y_length`, and
  rejects an inter-pulse noise window larger than `fft_size`
  (`NoiseExceedsFftSize`) instead of writing past the FFT buffer as C++
  does (synthesis.cpp:22-25); the check is on `synthesis()` only — direct
  internal-helper calls remain out of contract.
- D4C LoveTrain: `power_spectrum` zero-initialized, `boundary2` clamped
  to `fft_size-1` (C++ reads uninitialized memory / OOB-writes for
  fs ≤ 15800 / ≤ 7900).
- `SynthesisRealtime` out of scope (prototype: six behavioural
  divergences, latent UB, no consumer).

## Accepted tolerance divergences (not bugs)
- FFT backend Route A (`rustfft`/`realfft`); comparison is F0 RMSE < 1 Hz
  + V/U pattern match, SP correlation > 0.99, PSNR > 40 dB.
- c2c conjugation convention and unnormalized inverses reproduced exactly;
  explicit `÷ fft_size` at call sites.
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
- Support primitives (`decimate`, `interp1`, `interp1q`) and FFT wrappers
  are crate-private (public in C++ headers, internal-only consumers).
- `no-panic` applies to top-level public entry points; internal helpers
  keep `debug_assert!` preconditions.
