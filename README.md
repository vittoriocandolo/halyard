# Halyard

A snare and clap synthesizer that renders a short text patch to a sampler-ready WAV, the same way every time.

![The crack preset: its level over time and its spectrum](docs/figures/crack.svg)

Halyard synthesizes one voice: a drum head of up to four modes, up to four layers of one seeded noise for the stick and
the wires, up to two rims and a brush, summed into one saturator. It computes them at 32 times the sample rate and
band-limits them once with a frozen minimum-phase filter. Every render says whether its aliasing is demonstrated below
−100 dB, what dominates it and how much more drive it would take to leave that domain, and every file carries the patch
that made it.

Listen to the presets: [tone](docs/audio/tone.wav) · [crack](docs/audio/crack.wav) · [fat](docs/audio/fat.wav) ·
[driven](docs/audio/driven.wav) · [clap](docs/audio/clap.wav) · [snap](docs/audio/snap.wav);
[machine](docs/audio/machine.wav) · [house](docs/audio/house.wav) · [short-clap](docs/audio/short-clap.wav) ·
[rim-click](docs/audio/rim-click.wav) · [big-clap](docs/audio/big-clap.wav) · [long-snare](docs/audio/long-snare.wav);
the played [rimshot](docs/audio/rimshot.wav) · [cross-stick](docs/audio/cross-stick.wav) ·
[brush](docs/audio/brush.wav); and the swept [zap](docs/audio/zap.wav) · [reverse](docs/audio/reverse.wav) ·
[closing](docs/audio/closing.wav). They are matched in loudness (−27 LUFS), peak below −1 dBFS over seeds 1–16, and
every take of them is inside the validated domain with at least 16 dB of drive headroom. They are starting points: their
names never select hidden algorithms. The [gallery](docs/presets.md) shows each one's figure, report and patch.

## Features

- **A drum head.** The body is up to four modes at fixed ratios of the tuning, the ideal membrane's 1, 1.593, 2.136 and
  2.295 to start from, under one pitch glide, the higher modes dying first. `halyard tune` retunes the modes, the glide
  and the rattle together.
- **One noise, many layers.** Up to four layers of one seeded noise, each through its own band: a short wide layer is
  the stick, a longer one the wires, which `rattle` gates at the body's fundamental.
- **Rims and brushes.** Up to two rims of modes at their own frequencies, which the tuning and the glide leave alone,
  for rimshots and cross-sticks; and a brush, a layer whose band sweeps while it sounds.
- **Played, in plain knots.** `softer` strikes the same drum softer, its level, glide, rises and top moving together;
  `bursts`, `flam`, `roll` and `stack` write claps, grace notes, rolls and layered hits. Each prints a complete patch of
  ordinary knots, with no hidden parameter.
- **Aliasing, reported.** Every report says whether the render lies inside the validated domain, what dominates its
  aliasing and how much more drive it stands. `halyard verify` measures any patch against a reference rendered at 128
  times the base rate.
- **Takes and packs.** Round-robin takes share one gain, and `[takes]` strikes each slightly harder or softer, or
  earlier or later. `halyard pack` writes velocity layers on a square law and round robins, mapped by SFZ and checked in
  sfizz and liquidsfz.
- **Exact levels.** A gain, a sample peak or a true peak, measured exactly between the samples; loudness as BS.1770's
  largest momentary value. Overs are reported, never clipped.
- **Reproducible.** A patch renders bit for bit the same on one platform with the same NumPy and SciPy, and every file
  records its patch and its take; `halyard extract` gives the patch back.
- **Live audition.** Play patches on the backbeat over your loop, re-rendered on every save, or alternate them with the
  sample they should replace, matched in loudness, in a blind order.

## Install

Halyard needs Python 3.12 or later. From a checkout of this repository:

```
uv tool install ".[audition]"   # the halyard command, with live audition
pip install ".[audition]"       # or with pip, into the current environment
```

Audition plays through PortAudio, which `sounddevice` bundles on Windows and macOS. On Linux, install it from your
distribution, for example `sudo apt install libportaudio2`. Leave out `[audition]` to render only.

## Quick start

```
halyard init crack --tune D3 > snare.toml               # a complete starting patch (writes tune_hz = 146.832)
halyard audition snare.toml --watch --bpm 92 --with loop.wav     # on the backbeat, over the track's loop
halyard audition snare.toml --watch --against reference.wav --blind
halyard render snare.toml --out snare.wav --takes 8      # round-robin takes snare_rr1.wav … snare_rr8.wav
halyard verify snare.toml --takes 8                      # each take against its reference render
halyard extract snare_rr3.wav > take3.toml               # the exact patch of any exported file
halyard tune snare.toml F3 > snare-f3.toml               # retune: modes, glide and rattle follow
halyard stretch snare.toml all 0.8 > tight.toml          # fit every shape to a tempo
halyard init clap > clap.toml
halyard bursts clap.toml 'noise[1]' --count 4 --spacing 11 > clap-4.toml   # a clap train as ordinary knots
halyard softer snare.toml 12 > snare-12.toml             # the same drum struck 12 dB softer
halyard softer snare.toml 24 > snare-24.toml
halyard flam snare.toml --gap 25 > flam.toml             # a grace note 12 dB softer, 25 ms ahead
halyard roll snare.toml --count 4 --spacing 60 --crescendo 9 > roll.toml   # four strokes, louder to the last
halyard stack snare.toml clap.toml --db -4 > layered.toml   # a snare and a clap, one patch, one drive
halyard pack snare.toml snare-12.toml snare-24.toml --takes 6 --out kit/
```

A test runs these commands, all but `audition`, in this order. The editing commands print a complete, canonical patch
and never add a parameter, so every change is visible and can be edited further. Knots, layers and modes are numbered
from 1, as the parser's messages and the report number them: `noise[2].amp[3].ms` is the time of the third knot of the
second layer. Every command is also a Python function; the guide's [From Python](docs/guide.md#from-python) shows them,
in examples a test runs.

`halyard render` prints what it made:

```
tuning   185.000 Hz, F#3 +0.0 cents; modes 185.0, 294.7, 395.2 Hz
length   260.0 ms source, 261.9 ms exported (12571 samples at 48000 Hz, float32), seed 1
peak     -4.05 dBFS sample, -3.72 dBTP true
loudness -19.0 LUFS, the largest 400 ms momentary loudness (BS.1770)
domain   inside the validated domain: predicted aliasing -137 dB, margin 37.0 dB
         mostly kinks, 64% at noise[1].amp[2] (0.05 ms); drive headroom +21.5 dB
render   86 ms
```

The domain line is the renderer's own prediction of its aliasing error, relative to the output peak; inside means at
most −100 dB. The line under it says what dominates the prediction (saturation, or the kinks with the knot that
contributes most) and how much more drive the take stands before its status changes. Outside, the headroom is negative
and the line says what to lower `drive.db` to. For several takes the report gives each take's own judgement, the
loudness and peak spread, and flags a set whose loudness spreads over more than 1 dB. The
[user guide](docs/guide.md#reading-the-report) explains every line.

## Specifications

| Parameter | Value |
| -- | -- |
| Output | mono WAV: float32, or 24- or 16-bit PCM with seeded TPDF dither |
| Sample rates | 44.1, 48, 88.2, 96, 176.4 and 192 kHz; the 2× and 4× rates are the base rate's files with samples filled in |
| Internal rate | 32 × the base rate: 1411.2 or 1536 kHz |
| Decimators | frozen minimum-phase, flat to 0.00004 dB up to 20 kHz and at least 115.1 dB down from half the base rate |
| Aliasing | every render reports whether it lies inside the validated domain, where the error against the reference is below −100 dB; the presets keep at least 16 dB of drive headroom |
| Sources | a body of 1–4 modes tuned 40 Hz – 4 kHz, 1–4 noise layers, up to two rims of 1–8 modes, and a brush |
| Levels | a gain, or a sample or true peak target; nothing is ever clipped |
| True peak | read on the file's own reconstruction at 32 times the base rate, within about 0.00001 dB |
| Loudness | the largest momentary loudness, BS.1770's 400 ms window, at every rate |
| Length | the body's curves end by 2 s, the noise layers' and the brush's by 1 s |
| Render time | 0.12–0.15 s for a 0.5 s hit with three layers, about 0.3 s for a 2 s body and 1.5 s for a pack of 32 files, on a 12-core laptop |

## Documentation

- [User guide](docs/guide.md): the workflow, the editing commands, recipes, reading the report, audition, packs, use in
  a DAW, and the Python API.
- [Presets](docs/presets.md): every preset, with its sound, figure, report and patch.
- [Patch reference](docs/patch.md): every field, its range and what it does.
- [Design](docs/design.md): every stage of the sound, the validated domain, what makes a render reproducible, and a map
  of the code.
- [Validation](docs/validation.md): the measurements, from the numerical criteria to the adversarial grid and
  performance.
- [Changelog](CHANGELOG.md).

## Contributing

Contributions are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) explains how to report a bug, set up, test and propose a
change.

## Licence

Halyard is free software, under the [GNU General Public License](LICENSE), version 3 or later.

The sounds you make with it are yours. An additional permission in [NOTICE](NOTICE) lets you use the sounds Halyard
renders, the patches and SFZ maps it writes, and its presets under any terms you choose, in a track or in a sample pack
you sell.
