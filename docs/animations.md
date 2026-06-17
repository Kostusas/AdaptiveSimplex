# README Animations

The README GIFs are committed under `docs/assets/`:

- `docs/assets/level_set_comparison.gif`
- `docs/assets/two_peak_comparison.gif`

Raw frames and palettes are generated under `docs/generated/` and are ignored by
git. The frame generator lives at
`docs/tools/readme_comparison_frames.cpp`.

## Generate Frames

```bash
cmake -S . -B build/docs -DADAPTIVESIMPLEX_BUILD_DOC_TOOLS=ON
cmake --build build/docs --target adaptivesimplex_readme_comparison_frames

build/docs/adaptivesimplex_readme_comparison_frames \
  --case level-set \
  --output-dir docs/generated/level_set_frames

build/docs/adaptivesimplex_readme_comparison_frames \
  --case two-peak \
  --output-dir docs/generated/two_peak_frames
```

## Convert Frames To GIFs

```bash
mkdir -p docs/assets

ffmpeg -y -framerate 12 \
  -i docs/generated/level_set_frames/frame_%04d.ppm \
  -vf "palettegen" \
  docs/generated/level_set_palette.png

ffmpeg -y -framerate 12 \
  -i docs/generated/level_set_frames/frame_%04d.ppm \
  -i docs/generated/level_set_palette.png \
  -lavfi "paletteuse" \
  docs/assets/level_set_comparison.gif

ffmpeg -y -framerate 12 \
  -i docs/generated/two_peak_frames/frame_%04d.ppm \
  -vf "palettegen" \
  docs/generated/two_peak_palette.png

ffmpeg -y -framerate 12 \
  -i docs/generated/two_peak_frames/frame_%04d.ppm \
  -i docs/generated/two_peak_palette.png \
  -lavfi "paletteuse" \
  docs/assets/two_peak_comparison.gif
```

## Commit Policy

Commit updated GIFs under `docs/assets/`.

Do not commit `docs/generated/`; it contains raw frames and palette files.
