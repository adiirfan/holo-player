# holo-player

Shared video player code for [Holo Video](https://github.com/adiirfan/video-rs) and
[Holo Manga](https://github.com/adiirfan/manga-reader-rs). It holds the hard parts of
playback; each app keeps its own screens, controls and Android code.

| Crate | What it does |
|---|---|
| `holo-media` | HLS playlists and a local proxy for fMP4 streams, ASS/SSA/SRT/VTT subtitles, subtitle tracks and fonts inside MKV files, and drawing subtitles into an RGBA image |
| `holo-video-gl` | Draws video frames (from a SurfaceTexture, or YUV planes) and subtitle images with OpenGL ES 3.0, and can sharpen and enlarge frames with [Anime4K](https://github.com/bloc97/Anime4K) (`anime4k` module) or with one of three single-frame upscalers, Snapdragon GSR 1, AMD FSR 1 or NVIDIA NIS (`spatial` module, needs OpenGL ES 3.1), and can draw frames in between the video's own for smoother motion (`smooth` module, needs OpenGL ES 3.1) |
| `holo-av1` | Software AV1 decoding with a vendored [rav1d](https://github.com/memorysafety/rav1d), for phones whose chip cannot decode AV1 |

## Upscalers

`holo-video-gl` can enlarge low-resolution video to the size it is shown at, on the
phone's graphics chip:

| Upscaler | Licence | Notes |
|---|---|---|
| [Anime4K](https://github.com/bloc97/Anime4K) | MIT | Restore + Upscale x2 (S). Bold, clean lines. OpenGL ES 3.0. |
| [Snapdragon GSR 1](https://github.com/SnapdragonStudios/snapdragon-gsr) | BSD-3-Clause | Qualcomm's edge-aware single-pass upscaler. The lightest of the four. |
| [AMD FSR 1](https://github.com/GPUOpen-Effects/FidelityFX-FSR) | MIT | EASU + RCAS, ported to OpenGL ES with half-precision colour maths. |
| [NVIDIA NIS](https://github.com/NVIDIAGameWorks/NVIDIAImageScaling) | MIT | NVScaler as a compute shader. Enlarges at most 2x; the rest is a plain stretch. |

GSR, FSR and NIS need OpenGL ES 3.1. Below, a 1080p frame was shrunk to 360p and
compressed like a low-quality stream, then enlarged back to 1080p by each upscaler on a
phone with a Snapdragon 845. `examples/quality.rs` makes pictures like these from any
folder of frames.

![Eyes](.github/readme/upscalers-eyes.png)
![Shop corner](.github/readme/upscalers-shop.png)

<sub>Sample crops from *Hotel Inhumans* season 2, shown only to compare the upscalers. All rights belong to their owners.</sub>

## Smooth motion

The `smooth` module draws pictures in between the video's own frames on the graphics chip.
For each new drawing it works out how every part of the picture moved since the last one,
then shows evenly spaced steps along that movement: `rate` 2 shows two pictures for each
video frame (24 frames a second become 48), 5 shows five (120). `wanted_refresh()` says which
screen refresh rate suits the chosen rate, so the app can ask the screen for it.

Pictures are shown one video frame late, so each movement can be worked out before it is
needed. Where a movement cannot be followed (smoke, flashes, things appearing) it blends
instead of guessing, and scene cuts are shown as they are.

`examples/smooth_frames.rs` saves the halfway picture for a folder of frames, and
`examples/smooth_play.rs` plays a recorded clip through it off screen for side-by-side
comparisons.

## Using it

Pin a tag, never a branch:

```toml
holo-media = { git = "https://github.com/adiirfan/holo-player", tag = "v0.4.0" }
holo-video-gl = { git = "https://github.com/adiirfan/holo-player", tag = "v0.4.0" }
holo-av1 = { git = "https://github.com/adiirfan/holo-player", tag = "v0.4.0" }
```

Build settings do not travel with a dependency. An app using `holo-av1` should carry these
in its own workspace:

```toml
# Cargo.toml
[profile.release.package.rav1d]
opt-level = 3
```

```toml
# .cargo/config.toml
[target.aarch64-linux-android]
rustflags = ["-C", "link-arg=-Wl,-Bsymbolic"]
```

## Testing

```bash
cargo test -p holo-media
# holo-av1's decode test runs on an Android device:
cargo test -p holo-av1 --target aarch64-linux-android --release --no-run
# then push the test binary and tests/fixtures/testsrc_64x64_10f.ivf, and run it
# with HOLO_AV1_FIXTURE set to the clip's path.
```

## Licence

MIT. `third_party/rav1d` keeps its own licence (see its `COPYING`). The Anime4K shaders in
`crates/holo-video-gl/shaders/anime4k` are bloc97's, MIT licensed (see the `LICENSE` there).
The other shader folders keep their makers' licences, each with its `LICENSE` file:

- `shaders/sgsr`: Qualcomm's Snapdragon Game Super Resolution 1, BSD-3-Clause.
- `shaders/fsr`: a port to OpenGL ES 3.1 of AMD's FidelityFX Super Resolution 1 (EASU and RCAS), MIT.
- `shaders/nis`: NVIDIA Image Scaling 1.0.3, MIT. `NIS_Scaler_es.h` is NVIDIA's `NIS_Scaler.h`
  adapted for OpenGL ES; the note at its top lists the changes. `NIS_Config.h` is unchanged.
