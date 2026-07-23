# Changelog

All notable changes to AdaptiveSimplex are documented in this file.

## Unreleased

- Added previewless adaptive estimation with `preview_depth = 0` for
  integrands that provide intrinsic stopping and refinement estimates.

## 0.1.0 - 2026-06-16

- Initial header-only C++20 package for adaptive simplex integration.
- Added core dyadic mesh and simplex topology utilities.
- Added adaptive refinement loop, vertex cache integration, and optional OpenMP vertex evaluation.
- Added scalar and vector integration examples.
- Added CMake package export for `adaptivesimplex::core` and `adaptivesimplex::adaptive`.
