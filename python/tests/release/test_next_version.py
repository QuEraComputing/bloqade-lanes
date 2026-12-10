import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

# scripts/ is not an importable package, so load the module by path.
_ROOT = Path(__file__).resolve().parents[3]
_SCRIPT = _ROOT / "scripts" / "next_version.py"
_spec = importlib.util.spec_from_file_location("next_version", _SCRIPT)
assert _spec is not None and _spec.loader is not None
nv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nv)


def test_parse_version_parses_bare_release_version():
    assert nv.parse_version("0.13.1") == (0, 13, 1)


def test_parse_version_parses_zero_patch():
    assert nv.parse_version("0.14.0") == (0, 14, 0)


@pytest.mark.parametrize(
    "bad",
    [
        "0.14.0-dev",  # what main's pyproject.toml and Cargo.toml carry
        "0.14.0.dev0",  # what main's uv.lock carries
        "0.1.0rc1",
        "0.13",
        "v0.13.1",
        "",
        "0.013.1",  # leading zero: invalid SemVer, so Cargo rejects it
        "00.13.1",
    ],
)
def test_parse_version_refuses_non_bare_versions(bad):
    assert nv.parse_version(bad) is None


# These two constants are the repo-specific knobs. Pinning them keeps a
# careless edit from silently changing which tags count as "this line".
def test_convention_branch_shape():
    assert nv.BRANCH_RE.pattern == r"^release-(\d+)-(\d+)$"


def test_convention_tag_prefix():
    assert nv.TAG_PREFIX == "v"


def test_branch_minor_parses_release_branch():
    assert nv.branch_minor("release-0-13") == (0, 13)


@pytest.mark.parametrize(
    "bad",
    [
        "main",
        "release-0-13-backport-pr1194",
        "claude/release-0-13-fix",
        "release-0",
    ],
)
def test_branch_minor_refuses_non_release_branches(bad):
    assert nv.branch_minor(bad) is None


# The real tag list shape from this repo: a v0.1 line (only release candidates)
# and a v0.1x line coexist. A pattern-based match on "v0.1" sweeps in all of
# v0.11-v0.13.
REAL_ISH = [
    "v0.1.0rc1",
    "v0.1.0rc2",
    "v0.11.0",
    "v0.11.11",
    "v0.12.2",
    "v0.13.0",
    "v0.13.1",
]


def test_tags_on_line_does_not_confuse_minor_1_with_minor_11():
    # The v0.1 line has no parseable tags at all. A pattern-based match would
    # return the patch fields of every v0.1x tag.
    assert nv.tags_on_line(REAL_ISH, (0, 1)) == []


def test_tags_on_line_selects_the_intended_line():
    assert sorted(nv.tags_on_line(REAL_ISH, (0, 13))) == [0, 1]


def test_tags_on_line_skips_unparseable_tags():
    tags = ["v0.13.0", "v0.13.0rc1", "not-a-tag", "v0.13.1"]
    assert sorted(nv.tags_on_line(tags, (0, 13))) == [0, 1]


def test_tags_on_line_empty_when_line_has_no_tags():
    assert nv.tags_on_line(REAL_ISH, (0, 99)) == []


def test_compute_next_increments_from_pyproject_when_no_tags():
    # The pure rule. The command line never gets here with no tags: it refuses
    # an untagged line (test_cli_refuses_a_line_with_no_tags_yet), because
    # 0.14.1 would silently skip an unreleased 0.14.0.
    assert nv.compute_next((0, 14, 0), []) == "0.14.1"


def test_compute_next_increments_from_pyproject_when_it_leads():
    assert nv.compute_next((0, 13, 5), [0, 1, 2]) == "0.13.6"


def test_compute_next_increments_from_tags_when_they_lead():
    # A concurrent release already tagged 0.13.4 while this branch still
    # reads 0.13.2. Must not reuse 0.13.3.
    assert nv.compute_next((0, 13, 2), [0, 1, 2, 3, 4]) == "0.13.5"


def test_compute_next_ignores_gaps_in_the_tag_sequence():
    assert nv.compute_next((0, 13, 1), [0, 7]) == "0.13.8"


def test_compute_next_never_reuses_a_deleted_tag_number():
    # Tag v0.13.3 was deleted after a bad release; pyproject still reads
    # 0.13.3. Recovery must move forward, not re-cut 0.13.3.
    assert nv.compute_next((0, 13, 3), [0, 1, 2]) == "0.13.4"


# --- pyproject.toml ---------------------------------------------------------

# Shaped like this repo's: the [project] version sits above a dependencies list
# that itself contains version-like strings, and a later table also has a
# "version" key. An unanchored match hits the wrong one.
PYPROJECT = """\
[build-system]
requires = ["maturin>=1.4,<2.0"]
build-backend = "maturin"

[project]
name = "bloqade-lanes"
version = "0.13.1"
description = "Add your description here"
dependencies = [
    "kirin-toolchain~=0.22.14",
    "numpy>=2.2.6",
]

[tool.something]
version = "9.9.9"
"""


def test_reads_the_project_version():
    assert nv.read_version(PYPROJECT) == "0.13.1"


def test_writes_the_project_version():
    out = nv.write_version(PYPROJECT, "0.13.2")
    assert nv.read_version(out) == "0.13.2"


def test_write_version_does_not_touch_a_dependency_pin():
    out = nv.write_version(PYPROJECT, "0.13.2")
    assert '"kirin-toolchain~=0.22.14"' in out
    assert '"numpy>=2.2.6"' in out


def test_write_version_does_not_touch_another_tables_version():
    out = nv.write_version(PYPROJECT, "0.13.2")
    assert out.count('version = "9.9.9"') == 1


def test_write_version_preserves_everything_else_byte_for_byte():
    out = nv.write_version(PYPROJECT, "0.13.2")
    assert out == PYPROJECT.replace('version = "0.13.1"', 'version = "0.13.2"')


def test_read_version_raises_when_project_table_is_missing():
    with pytest.raises(ValueError, match="no \\[project\\] table"):
        nv.read_version('[tool.x]\nversion = "1.0.0"\n')


def test_read_version_raises_when_project_table_has_no_version():
    with pytest.raises(ValueError, match="no version"):
        nv.read_version('[project]\nname = "x"\n')


@pytest.mark.parametrize("raw", ["bloqade-lanes", "bloqade_lanes", "Bloqade.Lanes"])
def test_project_name_is_normalized_like_uv_lock(raw):
    text = PYPROJECT.replace('name = "bloqade-lanes"', f'name = "{raw}"')
    assert nv.read_project_name(text) == "bloqade-lanes"


# --- Cargo.toml -------------------------------------------------------------

# The [workspace.package] version sits between a [workspace] table and a
# [workspace.dependencies] table whose entries also say `version = ...`, both
# inline and as a table of their own.
CARGO = """\
[workspace]
members = ["crates/a", "crates/b"]
resolver = "2"

[workspace.package]
version = "0.13.1"

[workspace.dependencies]
serde = { version = "1", features = ["derive"] }

[workspace.dependencies.pyo3]
version = "0.29"
"""


def test_reads_the_cargo_workspace_version():
    assert nv.read_cargo_version(CARGO) == "0.13.1"


def test_write_cargo_version_preserves_everything_else_byte_for_byte():
    out = nv.write_cargo_version(CARGO, "0.13.2")
    assert out == CARGO.replace('version = "0.13.1"', 'version = "0.13.2"')


def test_write_cargo_version_does_not_touch_dependency_versions():
    out = nv.write_cargo_version(CARGO, "0.13.2")
    assert 'serde = { version = "1", features = ["derive"] }' in out
    assert 'version = "0.29"' in out


def test_read_cargo_version_raises_without_workspace_package():
    with pytest.raises(ValueError, match="no \\[workspace.package\\] table"):
        nv.read_cargo_version('[workspace]\nmembers = []\n\n[package]\nversion = "1"\n')


# --- uv.lock ----------------------------------------------------------------

# The root project's entry is the editable one. A dependency entry carries a
# registry source, and a dependency whose name merely starts with the project's
# must not match either.
LOCK = """\
version = 1
requires-python = ">=3.10"

[[package]]
name = "bloqade-circuit"
version = "0.15.6"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "bloqade-lanes"
version = "0.13.1"
source = { editable = "." }
dependencies = [
    { name = "bloqade-circuit" },
]

[[package]]
name = "bloqade-lanes-extra"
version = "0.13.1"
source = { registry = "https://pypi.org/simple" }
"""


def test_reads_the_root_lock_entry():
    assert nv.read_lock_version(LOCK, "bloqade-lanes") == "0.13.1"


def test_write_lock_version_only_touches_the_editable_entry():
    out = nv.write_lock_version(LOCK, "bloqade-lanes", "0.13.2")
    expected = LOCK.replace(
        'name = "bloqade-lanes"\nversion = "0.13.1"',
        'name = "bloqade-lanes"\nversion = "0.13.2"',
    )
    assert out == expected
    assert out.count('version = "0.13.1"') == 1  # bloqade-lanes-extra's


def test_read_lock_version_raises_when_root_entry_is_missing():
    with pytest.raises(ValueError, match="0 editable entries"):
        nv.read_lock_version(LOCK, "bloqade-nope")


@pytest.mark.parametrize(
    "version, spelled",
    [
        ("0.14.0", "0.14.0"),
        # main's pyproject.toml and Cargo.toml say 0.14.0-dev; uv.lock 0.14.0.dev0.
        ("0.14.0-dev", "0.14.0.dev0"),
    ],
)
def test_lock_form_spells_the_two_shapes_this_repo_uses(version, spelled):
    assert nv.lock_form(version) == spelled


@pytest.mark.parametrize(
    "bad",
    [
        "0.14.0.dev0",
        "0.14.0-dev1",
        "0.14.0rc1",
        "0.14",
        "v0.14.0",
        "",
        "0.14.0\n",
        "01.2.3",  # leading zeros: Cargo rejects these as invalid SemVer
        "0.14.00-dev",
    ],
)
def test_lock_form_refuses_anything_else(bad):
    assert nv.lock_form(bad) is None


# --- The command line -------------------------------------------------------


def make_root(tmp_path, pyproject=PYPROJECT, cargo=CARGO, lock=LOCK):
    (tmp_path / "pyproject.toml").write_text(pyproject, encoding="utf-8")
    (tmp_path / "Cargo.toml").write_text(cargo, encoding="utf-8")
    (tmp_path / "uv.lock").write_text(lock, encoding="utf-8")
    return tmp_path


def snapshot(root):
    return {
        name: (root / name).read_text(encoding="utf-8")
        for name in ("pyproject.toml", "Cargo.toml", "uv.lock")
    }


def run_cli(root, *args, tags=""):
    return subprocess.run(
        [sys.executable, str(_SCRIPT), "--root", str(root), *args],
        input=tags,
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_prints_next_version_and_exits_zero(tmp_path):
    root = make_root(tmp_path)
    before = snapshot(root)
    result = run_cli(
        root, "--branch", "release-0-13", "--tags-from", "-", tags="v0.13.0\nv0.13.1\n"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "0.13.2"
    assert snapshot(root) == before  # no --write, no changes


def test_cli_write_updates_all_three_files(tmp_path):
    root = make_root(tmp_path)
    result = run_cli(
        root, "--branch", "release-0-13", "--tags-from", "-", "--write", tags="v0.13.1"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "0.13.2"
    files = snapshot(root)
    assert nv.read_version(files["pyproject.toml"]) == "0.13.2"
    assert nv.read_cargo_version(files["Cargo.toml"]) == "0.13.2"
    assert nv.read_lock_version(files["uv.lock"], "bloqade-lanes") == "0.13.2"


def test_cli_write_heals_a_drifted_mirror(tmp_path):
    # release-0-11 once read 0.11.7 in pyproject.toml but 0.11.1 in Cargo.toml.
    # pyproject.toml decides the version; the mirror is brought along.
    cargo = CARGO.replace('version = "0.13.1"', 'version = "0.13.0"')
    root = make_root(tmp_path, cargo=cargo)
    result = run_cli(
        root, "--branch", "release-0-13", "--tags-from", "-", "--write", tags="v0.13.1"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "0.13.2"
    assert "Cargo.toml read '0.13.0'" in result.stderr
    assert (
        nv.read_cargo_version((root / "Cargo.toml").read_text(encoding="utf-8"))
        == "0.13.2"
    )


def test_cli_refuses_dev_version_with_exit_2(tmp_path):
    text = PYPROJECT.replace('version = "0.13.1"', 'version = "0.14.0-dev"')
    root = make_root(tmp_path, pyproject=text)
    before = snapshot(root)
    result = run_cli(root, "--branch", "release-0-14", "--tags-from", "-", "--write")
    assert result.returncode == 2
    assert result.stdout.strip() == ""
    assert "0.14.0-dev" in result.stderr
    assert snapshot(root) == before


def test_cli_refuses_branch_version_mismatch_with_exit_2(tmp_path):
    root = make_root(tmp_path)
    result = run_cli(root, "--branch", "release-0-12", "--tags-from", "-")
    assert result.returncode == 2
    assert result.stdout.strip() == ""
    assert "0.12" in result.stderr


def test_cli_refuses_a_line_with_no_tags_yet(tmp_path):
    # A fresh release-0-14 after `just set-version 0.14.0`, before anyone has
    # pushed v0.14.0. Computing 0.14.1 would mean 0.14.0 never ships; refuse
    # and say what to do instead. Tags from other lines do not count.
    text = PYPROJECT.replace('version = "0.13.1"', 'version = "0.14.0"')
    root = make_root(tmp_path, pyproject=text)
    before = snapshot(root)
    result = run_cli(
        root,
        "--branch",
        "release-0-14",
        "--tags-from",
        "-",
        "--write",
        tags="v0.13.0\nv0.13.1\nv0.1.0rc1\n",
    )
    assert result.returncode == 2
    assert result.stdout.strip() == ""
    assert "push v0.14.0 by hand first" in result.stderr
    assert snapshot(root) == before


def test_cli_refuses_non_release_branch_with_exit_2(tmp_path):
    root = make_root(tmp_path)
    result = run_cli(root, "--branch", "main", "--tags-from", "-")
    assert result.returncode == 2
    assert result.stdout.strip() == ""
    assert "main" in result.stderr


@pytest.mark.parametrize("missing", ["pyproject.toml", "Cargo.toml", "uv.lock"])
def test_cli_errors_with_exit_1_when_a_file_is_missing(tmp_path, missing):
    root = make_root(tmp_path)
    (root / missing).unlink()
    result = run_cli(root, "--branch", "release-0-13", "--tags-from", "-")
    assert result.returncode == 1
    assert missing in result.stderr


def test_cli_write_touches_nothing_when_a_mirror_field_is_missing(tmp_path):
    lock = LOCK.replace('source = { editable = "." }', 'source = { virtual = "." }')
    root = make_root(tmp_path, lock=lock)
    before = snapshot(root)
    result = run_cli(root, "--branch", "release-0-13", "--tags-from", "-", "--write")
    assert result.returncode == 1
    assert "uv.lock" in result.stderr
    assert snapshot(root) == before


# --- --set: the manual minor-release cut ------------------------------------


def test_set_cuts_a_release_branch_version(tmp_path):
    # The cut onto a new release-0-14 branch, from main's dev version. Run with
    # no tags on stdin and outside any git repository: --set reads neither.
    dev = PYPROJECT.replace('version = "0.13.1"', 'version = "0.14.0-dev"')
    root = make_root(tmp_path, pyproject=dev)
    result = run_cli(root, "--set", "0.14.0")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "0.14.0"
    files = snapshot(root)
    assert nv.read_version(files["pyproject.toml"]) == "0.14.0"
    assert nv.read_cargo_version(files["Cargo.toml"]) == "0.14.0"
    assert nv.read_lock_version(files["uv.lock"], "bloqade-lanes") == "0.14.0"


def test_set_dev_version_is_normalized_only_in_uv_lock(tmp_path):
    # main after the cut: the hyphenated form everywhere but uv.lock.
    root = make_root(tmp_path)
    result = run_cli(root, "--set", "0.15.0-dev")
    assert result.returncode == 0, result.stderr
    files = snapshot(root)
    assert nv.read_version(files["pyproject.toml"]) == "0.15.0-dev"
    assert nv.read_cargo_version(files["Cargo.toml"]) == "0.15.0-dev"
    assert nv.read_lock_version(files["uv.lock"], "bloqade-lanes") == "0.15.0.dev0"


@pytest.mark.parametrize("bad", ["0.15.0.dev0", "0.15", "v0.15.0", "01.2.3"])
def test_set_refuses_other_shapes_with_exit_2(tmp_path, bad):
    root = make_root(tmp_path)
    before = snapshot(root)
    result = run_cli(root, "--set", bad)
    assert result.returncode == 2
    assert result.stdout.strip() == ""
    assert bad in result.stderr
    assert snapshot(root) == before


def test_set_errors_with_exit_1_and_touches_nothing_when_a_field_is_missing(
    tmp_path,
):
    cargo = CARGO.replace("[workspace.package]", "[workspace.metadata]")
    root = make_root(tmp_path, cargo=cargo)
    before = snapshot(root)
    result = run_cli(root, "--set", "0.14.0")
    assert result.returncode == 1
    assert "Cargo.toml" in result.stderr
    assert snapshot(root) == before


@pytest.mark.parametrize(
    "args",
    [
        ("--set", "0.14.0", "--branch", "release-0-14"),  # both modes
        (),  # neither
    ],
)
def test_exactly_one_of_set_and_branch_is_required(tmp_path, args):
    root = make_root(tmp_path)
    before = snapshot(root)
    result = run_cli(root, *args)
    assert result.returncode == 2  # argparse's usage error
    assert "--set" in result.stderr and "--branch" in result.stderr
    assert snapshot(root) == before


# A git environment that ignores whatever the developer (or the CI image) has
# configured: no global or system config, and an identity supplied inline so
# `git commit` works on a machine that has never had user.email set.
GIT_ENV = {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_SYSTEM": os.devnull,
    "GIT_AUTHOR_NAME": "Test",
    "GIT_AUTHOR_EMAIL": "test@example.invalid",
    "GIT_COMMITTER_NAME": "Test",
    "GIT_COMMITTER_EMAIL": "test@example.invalid",
}


def _git(repo, *args, env):
    subprocess.run(
        ["git", *args], cwd=repo, env=env, check=True, capture_output=True, text=True
    )


# Every other CLI test feeds tags on stdin, but the workflow runs with the
# default --tags-from git. That path fails silently-wrong -- in a checkout
# without tags it prints a plausible version and exits 0 -- so it needs a
# real repository behind it rather than a mock.
def test_cli_reads_tags_from_git_by_default(tmp_path):
    env = {**os.environ, **GIT_ENV}
    make_root(tmp_path)
    _git(tmp_path, "init", "-q", "-b", "main", env=env)
    _git(tmp_path, "add", ".", env=env)
    _git(tmp_path, "commit", "-q", "-m", "initial", env=env)
    for tag in (
        "v0.13.0",
        "v0.13.1",
        "v0.13.4",  # ahead of the fixture's 0.13.1, so the tags must win
        "v0.13.0rc1",  # unparseable: skipped, not fatal
        "v0.1.9",  # another line: must not be swept in
        "v0.14.4",  # ditto, and ahead of this one
        "not-a-tag",  # no v prefix: never even listed
    ):
        _git(tmp_path, "tag", tag, env=env)

    # No --tags-from and no --root: exactly what the workflow runs.
    result = subprocess.run(
        [sys.executable, str(_SCRIPT), "--branch", "release-0-13"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    # 0.13.5 is reachable only by actually reading git: not fetching the
    # tags at all gives 0.13.2, and matching them by a truncated pattern
    # (^v0\.1) instead of by parsing sweeps in v0.1.9 and gives 0.13.10.
    assert result.stdout.strip() == "0.13.5"


def test_cli_reads_tags_from_the_root_not_the_working_directory(tmp_path):
    env = {**os.environ, **GIT_ENV}
    repo = tmp_path / "repo"
    repo.mkdir()
    make_root(repo)
    _git(repo, "init", "-q", "-b", "main", env=env)
    _git(repo, "add", ".", env=env)
    _git(repo, "commit", "-q", "-m", "initial", env=env)
    _git(repo, "tag", "v0.13.6", env=env)
    elsewhere = tmp_path / "elsewhere"  # not a git repository
    elsewhere.mkdir()
    result = subprocess.run(
        [sys.executable, str(_SCRIPT), "--root", str(repo), "--branch", "release-0-13"],
        cwd=elsewhere,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "0.13.7"


def test_cli_reports_git_failure_outside_a_repository(tmp_path):
    env = {**os.environ, **GIT_ENV}
    make_root(tmp_path)
    result = subprocess.run(
        [sys.executable, str(_SCRIPT), "--branch", "release-0-13"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    # The exit status alone would not say what went wrong, and this message
    # is what lands in the issue the workflow opens.
    assert "not a git repository" in result.stderr


# --- The real files ---------------------------------------------------------

# The fixtures above are a few synthetic lines; the real files are hundreds of
# lines with many tables. Asserted by shape only -- never the current version
# string, which would churn these tests on every release.


def _changed_lines(before: str, after: str) -> list[str]:
    old, new = before.splitlines(), after.splitlines()
    assert len(new) == len(old)
    return [b for a, b in zip(old, new) if a != b]


def test_real_pyproject_rewrites_exactly_one_line():
    text = (_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    changed = _changed_lines(text, nv.write_version(text, "9.9.9"))
    assert [line.strip() for line in changed] == ['version = "9.9.9"']


def test_real_cargo_toml_rewrites_exactly_one_line():
    text = (_ROOT / "Cargo.toml").read_text(encoding="utf-8")
    changed = _changed_lines(text, nv.write_cargo_version(text, "9.9.9"))
    assert [line.strip() for line in changed] == ['version = "9.9.9"']


def test_real_uv_lock_rewrites_exactly_one_line():
    name = nv.read_project_name((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    text = (_ROOT / "uv.lock").read_text(encoding="utf-8")
    changed = _changed_lines(text, nv.write_lock_version(text, name, "9.9.9"))
    assert [line.strip() for line in changed] == ['version = "9.9.9"']


def test_set_on_the_real_files_changes_one_line_in_each(tmp_path):
    for name in ("pyproject.toml", "Cargo.toml", "uv.lock"):
        (tmp_path / name).write_text(
            (_ROOT / name).read_text(encoding="utf-8"), encoding="utf-8"
        )
    result = run_cli(tmp_path, "--set", "9.9.9-dev")
    assert result.returncode == 0, result.stderr
    for name, spelled in [
        ("pyproject.toml", "9.9.9-dev"),
        ("Cargo.toml", "9.9.9-dev"),
        ("uv.lock", "9.9.9.dev0"),
    ]:
        before = (_ROOT / name).read_text(encoding="utf-8")
        after = (tmp_path / name).read_text(encoding="utf-8")
        changed = _changed_lines(before, after)
        assert [line.strip() for line in changed] == [f'version = "{spelled}"'], name


def test_real_files_read_back_what_was_written():
    pyproject = (_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    cargo = (_ROOT / "Cargo.toml").read_text(encoding="utf-8")
    lock = (_ROOT / "uv.lock").read_text(encoding="utf-8")
    name = nv.read_project_name(pyproject)
    assert nv.read_version(nv.write_version(pyproject, "9.9.9")) == "9.9.9"
    assert nv.read_cargo_version(nv.write_cargo_version(cargo, "9.9.9")) == "9.9.9"
    assert (
        nv.read_lock_version(nv.write_lock_version(lock, name, "9.9.9"), name)
        == "9.9.9"
    )
