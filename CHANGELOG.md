# Changelog

## world-rs v0.2.0 — 2026-09-29

Correctness and documentation release. All changes validated against the
C++ reference (pinned `d625e76`) via the `test/world-equivalence` harness
(242/242) plus the crate's accuracy suites.

- No-panic contract on degenerate inputs: out-of-range or degenerate
  arguments now return errors (or defined C++-matching results) instead of
  panicking — new `StoneMaskError::InvalidXLength`,
  `CheapTrickError::InvalidFftSize` (fft-size/sample-rate coupling),
  `SynthesisError::NoiseExceedsFftSize`, and defined handling of
  degenerate DIO/Harvest lengths. CheapTrick guard is safe up to
  astronomic sample rates (saturating arithmetic).
- DIO band count: removed the silent 256-band clamp — band count now
  matches C++ exactly (e.g. 463 bands for 1–800 Hz at 48 channels/octave);
  oversized plans are rejected by the overflow-safe `TooManyFrames`
  budget guard.
- Harvest: refine-stage budget overruns are now a loud
  `ExceedsRefineBudget` rejection instead of silently dropped candidates;
  multi-section signals are handled with full C++ fidelity (mean
  accumulation + mirror quirk), covered by a new multi-section accuracy
  vector.
- Resampler: index arithmetic is now 32-bit-safe (u64 counters, saturated
  capacity) for the wasm32 target. **Breaking:** `PolyphaseStream::write`
  now returns `Result` and rejects streams past `MAX_RESAMPLE_LEN`
  (100 M samples on either axis) with `ResampleError::StreamTooLong`;
  unbounded identity (`l == m == 1`) streaming stays infallible.
- Docs: `docs/world-divergences.md` now documents every known
  deviation/tolerance; resampler docs corrected (zero-rate empty-return,
  guarded rate set, sweep evidence). `StoneMaskError::NonFiniteSampleRate`
  message now states the true accepted range `[1, 1e9]`.

## world-rs v0.1.0 — 2026-09-12

Initial release, ported from the vocoder workspace.

- Pure-Rust WORLD vocoder: DIO, Harvest, StoneMask, CheapTrick, D4C, Synthesis.
- Polyphase resampler (`audiojs/resample` port, f32 I/O).
- Validated against the C++ reference (pinned `d625e76`) via the
  `test/world-equivalence` harness; see `docs/` for per-algorithm notes.
