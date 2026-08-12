# Changelog

All notable changes to AdaptiveSimplex are documented in this file.

## Unreleased

- Streamed simplex estimates through singular `estimate_simplex(...)` calls and
  reduced active storage to one integral-sized value per simplex.
- Changed stopping policies to update their accumulator directly with
  `add_local_estimate(...)` and `remove_local_estimate(...)`, then compute
  `error(accumulator, global_correction)`.
- **Breaking:** removed `SimplexEstimate::preview` and the bulk
  `estimate_simplices(...)` protocol. Hand-written integrands now return one
  compact estimate at a time; reconstruct preview as `coarse + correction`
  when needed.
- Downstream FermiSimplex must migrate separately: evaluate the current mesh
  as a batch before singular estimation, consume density corrections directly,
  and use the compact refinement context for scores. A positive-depth stopping
  policy that depends on preview-only data must encode that data in the retained
  correction value or be redesigned; the discarded coarse value is unavailable
  when the simplex is later removed.
- Added previewless adaptive estimation with `preview_depth = 0` for
  integrands that provide intrinsic stopping and refinement estimates.

## 0.1.0 - 2026-06-16

- Initial header-only C++20 package for adaptive simplex integration.
- Added core dyadic mesh and simplex topology utilities.
- Added adaptive refinement loop, vertex cache integration, and optional OpenMP vertex evaluation.
- Added scalar and vector integration examples.
- Added CMake package export for `adaptivesimplex::core` and `adaptivesimplex::adaptive`.
