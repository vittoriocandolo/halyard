# Copyright (C) 2026 Vittorio Candolo
# SPDX-License-Identifier: GPL-3.0-or-later

"""The documentation tells the truth: generated parts current, links whole, examples as the code prints them."""

import re
import runpy
import shlex
import tomllib
from pathlib import Path
from typing import Any

import pytest

from docs import build
from halyard_synth import cli
from halyard_synth.patch import loads
from hatch_build import ReadmeHook
from tools import balance, readme

from .conftest import EXAMPLE

ROOT = Path(__file__).resolve().parent.parent
PAGES = [ROOT / "README.md", ROOT / "CONTRIBUTING.md", ROOT / "CHANGELOG.md", *sorted((ROOT / "docs").glob("*.md"))]
LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)\)")
GUARD = 'if __name__ == "__main__":'
PYTHON_EXAMPLES = 4  # in the user guide, at least
QUICK_START = 10  # commands in the README's quick start, at least
D3_HZ = 146.832
REPORT = re.compile(r"```\n(tuning .*?)```", re.DOTALL)


@pytest.fixture
def read_pyproject() -> dict[str, Any]:
    """Return the project's pyproject.toml, parsed."""
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_the_generated_docs_are_current(tmp_path: Path) -> None:
    """Build the figures, sounds and gallery afresh, and find every one as recorded in docs/."""
    stale = [
        path.relative_to(tmp_path)
        for path in build.build(tmp_path)
        if not build.current(path, build.DOCS / path.relative_to(tmp_path))
    ]
    assert not stale, f"run `uv run python -m docs.build`: {stale}"


def test_the_guides_balance_is_what_the_tool_measures() -> None:
    """Measure every preset against Ballast's kicks, and find the guide's table as the tool writes it."""
    guide = balance.GUIDE.read_text(encoding="utf-8")
    start, end = balance.in_guide(guide)
    assert guide[start:end] == balance.table(balance.rows()), "run `uv run python -m tools.balance --write`"

    plain = balance.KICKS.parent / "balance.py"  # a file with no patch from Ballast in it
    with pytest.raises(ValueError, match="no patch from Ballast"):
        balance.ballast_patch(plain)


def test_the_gallery_describes_every_preset_and_no_other() -> None:
    """Find the user guide's table of presets naming exactly the shipped presets, in their order."""
    assert list(build.descriptions()) == list(cli.PRESETS)


def slug(heading: str) -> str:
    """Return a heading's anchor, as GitHub makes it."""
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


def anchors(page: Path) -> set[str]:
    """Return a page's headings' anchors."""
    text = page.read_text(encoding="utf-8")
    return {slug(m[1]) for m in re.finditer(r"^#+ (.+)$", text, re.MULTILINE)}


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(ROOT)))
def test_every_link_leads_somewhere(page: Path) -> None:
    """Find every relative link of every page naming a file that exists, and every anchor a heading there."""
    for target in LINK.findall(page.read_text(encoding="utf-8")):
        if target.startswith(("http://", "https://", "mailto:")):
            continue
        path, _, anchor = target.partition("#")
        found = (page.parent / path).resolve() if path else page
        assert found.exists(), f"{page.name}: {target}"
        if anchor:
            assert anchor in anchors(found), f"{page.name}: {target}"


def test_every_figure_and_sound_is_shown() -> None:
    """Find every generated figure and sound linked from some page, so none is left behind."""
    linked = {
        (page.parent / target.partition("#")[0]).resolve()
        for page in PAGES
        for target in LINK.findall(page.read_text(encoding="utf-8"))
    }
    for folder in (build.FIGURES, build.AUDIO):
        for path in folder.iterdir():
            assert path.resolve() in linked, f"{path.relative_to(ROOT)} is shown nowhere"
    assert {path.stem for path in build.AUDIO.iterdir()} == set(cli.PRESETS)


def example() -> str:
    """Return the patch reference's example patch."""
    text = (ROOT / "docs" / "patch.md").read_text(encoding="utf-8")
    found = re.search(r"```toml\n(.*?)```", text, re.DOTALL)
    assert found is not None
    return found[1]


@pytest.mark.parametrize("page", [ROOT / "README.md", ROOT / "docs" / "guide.md"], ids=["README", "GUIDE"])
def test_the_example_report_is_what_the_code_prints(page: Path) -> None:
    """Find the report shown in the README and the user guide the report of the README's patch, but its time."""
    shown = REPORT.findall(page.read_text(encoding="utf-8"))
    assert shown, page.name
    for block in shown:
        lines = [line for line in block.rstrip("\n").splitlines() if not line.startswith("render ")]
        assert "\n".join(lines) == build.report_text(loads(example()))


def test_the_documented_example_is_the_tests_example() -> None:
    """Find the patch reference's example the one the tests use."""
    assert loads(example()) == loads(EXAMPLE)


def test_the_readme_on_pypi_links_into_the_repository_at_the_release(read_pyproject: dict[str, Any]) -> None:
    """Fill the package's readme as the build does, and find its links absolute, at the tag, each to a file there is."""
    project = read_pyproject["project"]
    metadata: dict[str, Any] = {"urls": project["urls"], "version": project["version"]}
    ReadmeHook(str(ROOT), {}).update(metadata)
    assert metadata["readme"]["content-type"] == "text/markdown"
    repository, tag = project["urls"]["Repository"], f"v{project['version']}"
    page = f"{repository}/blob/{tag}/"
    raw = f"{repository.replace('https://github.com/', 'https://raw.githubusercontent.com/')}/{tag}/"
    found = LINK.findall(metadata["readme"]["text"])
    assert all(t.startswith(("https://", "#")) for t in found)
    pages = [t.removeprefix(page).partition("#")[0] for t in found if t.startswith(page)]
    media = [t.removeprefix(raw) for t in found if t.startswith(raw)]
    assert "docs/guide.md" in pages
    assert any(t.startswith("docs/figures/") for t in media)
    assert not [t for t in pages + media if not (ROOT / t).exists()]
    assert not [t for t in pages if t.endswith(readme.MEDIA)]
    assert all(url.startswith(repository) for url in project["urls"].values())


def test_a_readmes_web_links_and_anchors_stay_as_they_are() -> None:
    """Point pages at the repository and media at the raw files, and leave web addresses and anchors alone."""
    text = "[guide](docs/guide.md) ![fig](docs/figures/a.svg) [a sound](docs/audio/a.wav)"
    alone = "[the web](https://example.org/x.md) [here](#install) <mailto:someone@example.org>"
    assert readme.absolute(f"{text} {alone}", "https://github.com/someone/drum", "v1.2.3") == (
        "[guide](https://github.com/someone/drum/blob/v1.2.3/docs/guide.md) "
        "![fig](https://raw.githubusercontent.com/someone/drum/v1.2.3/docs/figures/a.svg) "
        f"[a sound](https://raw.githubusercontent.com/someone/drum/v1.2.3/docs/audio/a.wav) {alone}"
    )


def quick_start() -> list[str]:
    """Return the README's quick start, one command a line, without the comments."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    block = text[text.index("## Quick start") :]
    start = block.index("```\n") + len("```\n")
    block = block[start : block.index("\n```", start)]
    return [line.split("  #")[0].strip() for line in block.splitlines()]


def test_the_quick_start_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run every command of the README's quick start but audition, in order, each one succeeding."""
    monkeypatch.chdir(tmp_path)
    commands = quick_start()
    assert len(commands) >= QUICK_START
    assert all(c.startswith("halyard ") for c in commands)
    for command in commands:
        words = shlex.split(command)[1:]
        if words[0] == "audition":  # it needs a sound device and your loop
            continue
        assert cli.main(words) == 0, command
    assert loads((tmp_path / "snare.toml").read_text(encoding="utf-8")).body.tune_hz == D3_HZ  # as it says
    assert any((tmp_path / "kit").glob("*.sfz"))


def test_the_guides_python_examples_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the user guide's Python examples, in order, as a reader would save them."""
    monkeypatch.chdir(tmp_path)
    text = (ROOT / "docs" / "guide.md").read_text(encoding="utf-8")
    examples = re.findall(r"```python\n(.*?)```", text, re.DOTALL)
    assert len(examples) >= PYTHON_EXAMPLES
    # The examples that build on each other make one script; one with the main guard is a script of its own.
    scripts = ["\n".join(e for e in examples if GUARD not in e), *(e for e in examples if GUARD in e)]
    for i, code in enumerate(scripts):
        script = tmp_path / f"example{i}.py"
        script.write_text(code, encoding="utf-8")  # saved as a reader would
        runpy.run_path(str(script), run_name="__main__")
    assert any((tmp_path / "kit").glob("*.sfz"))
