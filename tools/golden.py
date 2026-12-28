# Copyright (C) 2026 Vittorio Candolo
# SPDX-License-Identifier: GPL-3.0-or-later

"""Write the golden renders that tests/test_golden.py compares against (docs/design.md: Reproducibility).

Regenerate them only for a deliberate change to the sound, and say so in the commit.

    uv run python -m tools.golden
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from halyard_synth.cli import PRESETS, preset_text
from halyard_synth.patch import loads
from halyard_synth.render import export, render_takes
from tools import say

if TYPE_CHECKING:
    from collections.abc import Sequence

GOLDEN = Path(__file__).resolve().parent.parent / "tests" / "golden"
TAKES = 2  # two takes each, so the seeds of a set are pinned too


def main(argv: Sequence[str] | None = None) -> int:
    """Render and write every preset's golden takes."""
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    GOLDEN.mkdir(parents=True, exist_ok=True)
    for name in PRESETS:
        p = loads(preset_text(name))
        audio, report = render_takes(p, TAKES)
        for a, take in zip(audio, report.takes, strict=True):
            export(GOLDEN / f"{name}_rr{take.number}.wav", a, p, report, take)
        say(f"{name}: {audio[0].size} samples × {TAKES} takes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
