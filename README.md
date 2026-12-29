# Splatinator 2

Video or photos to a Gaussian splat, in Rust, tuned for this laptop (i7-10510U, MX330 with 2 GB, Linux).
The original Windows/Python version is on the [`python` branch](../../tree/python).

    target/release/splatinator                     open the window
    target/release/splatinator make VIDEO -o DIR   the same from a terminal (--quality, --fps, --steps, --no-train)
    target/release/splatinator view DIR            open a result
    ./setup.sh                                     reinstall COLMAP, ffmpeg and Brush, and rebuild (no sudo, about 4.5 GB)

The result is `DIR/splat.ply`; the time per step is in `DIR/timings.tsv`. Running a project again replaces its own files.

## What makes it suit this machine

- One decoding pass, on the Intel GPU when it can, shrunk on the way in. The sharpest of up to 4 candidates is kept per frame.
- COLMAP finds and matches features on the MX330. It must be a CUDA 12 build: CUDA 13 dropped this card.
- Sets above 120 images use fewer features per image (matching 236 images: 90 s -> 15 s).
- Camera solver: COLMAP's step-by-step one with fewer adjustment rounds. The global solver was less accurate here
  (0.69-0.90 px against 0.62 px on 72 images), so it is only the second chance.
- Training size and splat count are capped to fit 2 GB. Brush's GPU tuning is kept in `~/.cache/splatinator`.
- Jobs pause above 94 C (CPU) or 84 C (GPU) and continue once cooled.

Not settled yet: the best splat growth settings, and the High preset has not been tested.
