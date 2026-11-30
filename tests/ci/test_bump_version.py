from pathlib import Path
from runpy import run_path

import pytest

script = run_path(str(Path(__file__).resolve().parents[2] / ".github/bump_version.py"))
infer_bump = script["infer_bump"]
bump_version = script["bump_version"]


@pytest.mark.parametrize(
    ("names", "expected"),
    [
        (["change.fixed.md"], "patch"),
        (["change.changed"], "patch"),
        (["fix.fixed.md", "feature.added.md"], "minor"),
        (["feature.removed.md"], "minor"),
        (["feature.added.md", "api.breaking.md"], "major"),
    ],
)
def test_infer_bump(tmp_path, names, expected):
    for name in names:
        (tmp_path / name).touch()
    assert infer_bump(tmp_path) == expected


def test_infer_bump_without_fragments(tmp_path, capsys):
    (tmp_path / ".gitkeep").touch()
    with pytest.raises(SystemExit) as exc:
        infer_bump(tmp_path)
    assert exc.value.code == 1
    assert capsys.readouterr().err == "No changelog fragments found\n"


@pytest.mark.parametrize(
    ("bump", "expected"),
    [("major", "2.0.0"), ("minor", "1.3.0"), ("patch", "1.2.10")],
)
def test_bump_version(bump, expected):
    assert bump_version("1.2.9", bump) == expected
