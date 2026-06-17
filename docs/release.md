# Release Process

AdaptiveSimplex uses SemVer-style versions:

- Patch releases fix bugs and documentation.
- Minor releases add compatible APIs or examples.
- Major releases may remove or change public APIs.

Release tags use `vX.Y.Z`, matching the CMake project version.

## Checklist

1. Update `project(VERSION ...)` in `CMakeLists.txt`.
2. Update `CHANGELOG.md` with the release date and notable changes.
3. Update `CITATION.cff` version and `date-released`.
4. Run `bash ci/run-cmake-package-check.sh`.
5. Create and push an annotated tag, for example `v0.1.0`.
6. Create matching releases on GitHub and GitLab.
7. Confirm both GitHub Actions and GitLab CI passed for the tag.
