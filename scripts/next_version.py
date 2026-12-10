#!/usr/bin/env python3
"""Compute and write the next patch version for a bloqade-lanes release line.

``--branch release-X-Y [--write]`` is the patch release, run by
.github/workflows/release-tag.yml. Kept as a script with unit tests rather than
inline YAML because the version arithmetic is the part of the release pipeline
that can ship a wrong version rather than failing loudly.

``--set VERSION`` writes a version given outright, for the minor-release cut
that stays manual (``just set-version``): e.g. ``0.14.0`` on a new
release-0-14 branch, then ``0.15.0-dev`` on main.

This repository carries its version in three files, and a release must move
all three together:

- ``pyproject.toml`` ``[project] version``: the source of truth. It is the
  version maturin stamps on the wheel and PyPI publishes, so it alone feeds
  the version rule.
- ``Cargo.toml`` ``[workspace.package] version``: what every crate inherits
  through ``version.workspace = true``, including the CLI and C library bundled
  into the wheel. Rewritten to match.
- ``uv.lock``: the root project's own entry. CI runs ``uv sync --locked``,
  which rejects a lockfile whose self-version is stale, so leaving it behind
  would fail CI on the release branch's next PR. Rewritten to match.

Standard library only, and deliberately no TOML parser: tomllib is 3.11+, but
``just set-version`` runs this with a bare ``python3``, which on macOS may be
the system 3.9 (see below). Pulling in tomlkit for a few dozen lines of text
handling is not worth a dependency. Operating on raw text also preserves
each file's formatting and comments byte for byte.
"""

# The workflow runs this with the runner's bare `python3`, not the project's
# interpreter, and macOS's system python3 is still 3.9. Deferring annotations
# keeps the PEP 604 hints below from being evaluated on an interpreter that
# predates them.
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

# --- Repo conventions -------------------------------------------------------
# The knobs another repository would change. Kept as constants rather than CLI
# flags: this script is copied per repo, so a flag would only mean the workflow
# and the script must agree about a regex passed through YAML quoting. The
# label name is NOT here -- it lives in vars.RELEASE_LABEL, because the workflow
# tests it in a job-level `if:` where only `vars` is available.
BRANCH_RE = re.compile(r"^release-(\d+)-(\d+)$")  # release-0-13
TAG_PREFIX = "v"  # v0.13.1
# ----------------------------------------------------------------------------

# Canonical numeric components only: 0, or no leading zero. SemVer -- and so
# Cargo -- rejects "01.2.3", and PEP 440 would quietly normalize it to "1.2.3"
# in uv.lock, so the three files would disagree about a version that is not
# valid in one of them anyway.
_NUM = r"(0|[1-9]\d*)"
VERSION_RE = re.compile(rf"^{_NUM}\.{_NUM}\.{_NUM}$")


def parse_version(text: str) -> tuple[int, int, int] | None:
    """Parse a bare X.Y.Z version. Returns None for anything else.

    None means "refuse", not "error": a -dev suffix is a legitimate state for a
    branch to be in, it just is not one this tool will compute a release from.
    """
    match = VERSION_RE.fullmatch(text.strip())
    if match is None:
        return None
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def branch_minor(branch: str) -> tuple[int, int] | None:
    """Extract (major, minor) from a release branch name, else None."""
    match = BRANCH_RE.fullmatch(branch.strip())
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def tags_on_line(tags: list[str], minor: tuple[int, int]) -> list[int]:
    """Patch numbers of tags belonging to one release line.

    Matched by parsing three integer fields, NOT by pattern. In this repo a
    v0.1 line and a v0.1x line coexist, so glob "v0.1*" (or regex "^v0\\.1")
    sweeps in every v0.11, v0.12 and v0.13 tag and would hand a release-0-1
    branch a next version of 0.1.12. Tags that do not parse (the v0.1.0rc1 this
    repo actually has) are skipped, not fatal.
    """
    patches = []
    for tag in tags:
        if not tag.startswith(TAG_PREFIX):
            continue
        parsed = parse_version(tag[len(TAG_PREFIX) :])
        if parsed is None:
            continue
        major, minor_field, patch = parsed
        if (major, minor_field) == minor:
            patches.append(patch)
    return patches


def compute_next(current: tuple[int, int, int], patches: list[int]) -> str:
    """next = max(current patch, highest tagged patch) + 1.

    Maxing over both sources rather than just incrementing pyproject.toml is
    what stops a version number ever being reused: a tag deleted during
    recovery does not pull the sequence backwards, because pyproject.toml has
    already advanced past it.
    """
    major, minor, patch = current
    highest = max([patch, *patches])
    return f"{major}.{minor}.{highest + 1}"


# --- Locating values in the raw file text -----------------------------------
# Every read and write goes through a single locator per file, so reading and
# writing cannot drift apart.

NEXT_TABLE_RE = re.compile(r"^\[", re.MULTILINE)


def _locate_key(text: str, table: str, key: str, path: str) -> re.Match[str]:
    """Find `key = "..."` inside the named TOML table.

    Anchored to the table on purpose. An unanchored search would happily match
    a dependency pin or another table's version key, and silently rewrite the
    wrong line.
    """
    header = re.compile(rf"^\[{re.escape(table)}\]\s*$", re.MULTILINE)
    found = header.search(text)
    if found is None:
        raise ValueError(f"{path} has no [{table}] table")

    body_start = found.end()
    next_table = NEXT_TABLE_RE.search(text, body_start)
    body_end = next_table.start() if next_table else len(text)

    line = re.compile(rf'^{re.escape(key)}\s*=\s*"([^"]*)"\s*$', re.MULTILINE)
    match = line.search(text, body_start, body_end)
    if match is None:
        raise ValueError(f"{path} [{table}] table has no {key}")
    return match


def _replace(text: str, match: re.Match[str], value: str) -> str:
    return text[: match.start(1)] + value + text[match.end(1) :]


def read_version(text: str) -> str:
    """The [project] version in pyproject.toml."""
    return _locate_key(text, "project", "version", "pyproject.toml").group(1)


def write_version(text: str, version: str) -> str:
    match = _locate_key(text, "project", "version", "pyproject.toml")
    return _replace(text, match, version)


def read_project_name(text: str) -> str:
    """The [project] name in pyproject.toml, normalized the way uv.lock is."""
    raw = _locate_key(text, "project", "name", "pyproject.toml").group(1)
    return re.sub(r"[-_.]+", "-", raw).lower()


def read_cargo_version(text: str) -> str:
    """The [workspace.package] version in the workspace Cargo.toml."""
    return _locate_key(text, "workspace.package", "version", "Cargo.toml").group(1)


def write_cargo_version(text: str, version: str) -> str:
    match = _locate_key(text, "workspace.package", "version", "Cargo.toml")
    return _replace(text, match, version)


def _locate_lock_entry(text: str, name: str) -> re.Match[str]:
    """Find the root project's own [[package]] entry in uv.lock.

    Keyed on the editable "." source as well as the name: that is what marks
    the entry as this project rather than a dependency, and uv writes the
    name, version and source lines of an entry in exactly this order.
    """
    entry = re.compile(
        r"^\[\[package\]\]\n"
        rf'name = "{re.escape(name)}"\n'
        r'version = "([^"]*)"\n'
        r'source = \{ editable = "\." \}$',
        re.MULTILINE,
    )
    matches = list(entry.finditer(text))
    if len(matches) != 1:
        raise ValueError(
            f"uv.lock has {len(matches)} editable entries for {name!r}, expected 1"
        )
    return matches[0]


def read_lock_version(text: str, name: str) -> str:
    return _locate_lock_entry(text, name).group(1)


def write_lock_version(text: str, name: str, version: str) -> str:
    return _replace(text, _locate_lock_entry(text, name), version)


DEV_RE = re.compile(rf"^({_NUM}\.{_NUM}\.{_NUM})-dev$")


def lock_form(version: str) -> str | None:
    """How uv.lock spells a version this repo uses, or None for any other.

    uv records the PEP 440-normalized form, so main's ``0.14.0-dev`` appears in
    uv.lock as ``0.14.0.dev0`` while pyproject.toml and Cargo.toml keep the
    hyphen. Only the two shapes this repo actually carries are accepted:
    anything else is refused rather than normalized by a half-implementation
    of PEP 440.
    """
    if VERSION_RE.fullmatch(version):
        return version
    match = DEV_RE.fullmatch(version)
    if match is None:
        return None
    return f"{match.group(1)}.dev0"


# ----------------------------------------------------------------------------

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_REFUSED = 2


def _read_tags(source: str, root: str) -> list[str]:
    if source == "-":
        return sys.stdin.read().split()
    # In --root, not the working directory: the tags belong to the same
    # checkout as the files, and a caller elsewhere would otherwise read some
    # other repository's tags, or fail outside one.
    out = subprocess.run(
        ["git", "tag", "--list", f"{TAG_PREFIX}*"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.split()


def _read(path: str) -> str:
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def _write(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


FILES = ("pyproject.toml", "Cargo.toml", "uv.lock")


def _load(root: str) -> tuple[dict[str, str], dict[str, str], str]:
    """Read the three files and locate every field in them, or raise.

    Located now, not just at write time, so a missing field fails before
    anything is computed -- and on a run without --write too. Returns the
    paths, the texts, and the project name uv.lock files the root entry under.
    """
    paths = {name: os.path.join(root, name) for name in FILES}
    texts = {name: _read(path) for name, path in paths.items()}
    project = read_project_name(texts["pyproject.toml"])
    read_version(texts["pyproject.toml"])
    read_cargo_version(texts["Cargo.toml"])
    read_lock_version(texts["uv.lock"], project)
    return paths, texts, project


def _write_all(
    paths: dict[str, str], texts: dict[str, str], project: str, version: str
) -> int:
    lock_version = lock_form(version)
    if lock_version is None:  # callers validate first; this is the backstop
        raise ValueError(f"cannot spell {version!r} in uv.lock")
    # All three texts are built before any file is touched, so a failure here
    # cannot leave the tree half-bumped.
    updated = {
        "pyproject.toml": write_version(texts["pyproject.toml"], version),
        "Cargo.toml": write_cargo_version(texts["Cargo.toml"], version),
        "uv.lock": write_lock_version(texts["uv.lock"], project, lock_version),
    }
    try:
        for name, text in updated.items():
            _write(paths[name], text)
    except OSError as err:
        print(f"error: {err}", file=sys.stderr)
        return EXIT_ERROR
    return EXIT_OK


def _set(root: str, version: str) -> int:
    """--set: write a version given outright, for cutting a minor release."""
    if lock_form(version) is None:
        print(f"refusing: {version!r} is neither X.Y.Z nor X.Y.Z-dev", file=sys.stderr)
        return EXIT_REFUSED
    try:
        paths, texts, project = _load(root)
    except (OSError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return EXIT_ERROR
    status = _write_all(paths, texts, project, version)
    if status == EXIT_OK:
        print(version)
    return status


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--branch",
        help="compute the next patch version for this release branch, "
        "e.g. release-0-13",
    )
    mode.add_argument(
        "--set",
        dest="set_version",
        metavar="VERSION",
        help="write VERSION (X.Y.Z or X.Y.Z-dev) to all three files; "
        "implies --write",
    )
    parser.add_argument(
        "--root",
        default=".",
        help="directory holding pyproject.toml, Cargo.toml and uv.lock",
    )
    parser.add_argument("--tags-from", default="git", choices=["git", "-"])
    parser.add_argument(
        "--write",
        action="store_true",
        help="rewrite all three files with the computed version",
    )
    args = parser.parse_args(argv)

    if args.set_version is not None:
        return _set(args.root, args.set_version)

    minor = branch_minor(args.branch)
    if minor is None:
        print(f"refusing: {args.branch!r} is not a release branch", file=sys.stderr)
        return EXIT_REFUSED

    try:
        paths, texts, project = _load(args.root)
        tags = _read_tags(args.tags_from, args.root)
    except (OSError, ValueError, subprocess.CalledProcessError) as err:
        # CalledProcessError stringifies to the exit status alone, so git's own
        # "fatal: not a git repository" would be lost. Exit 1 makes the workflow
        # open an issue; the status number by itself does not say what to fix.
        detail = (getattr(err, "stderr", "") or "").strip()
        print(f"error: {err}" + (f": {detail}" if detail else ""), file=sys.stderr)
        return EXIT_ERROR

    raw = read_version(texts["pyproject.toml"])
    mirrors = {
        "Cargo.toml": read_cargo_version(texts["Cargo.toml"]),
        "uv.lock": read_lock_version(texts["uv.lock"], project),
    }

    current = parse_version(raw)
    if current is None:
        print(
            f"refusing: version {raw!r} is not a bare X.Y.Z; "
            "a release line must carry a released version",
            file=sys.stderr,
        )
        return EXIT_REFUSED

    if current[:2] != minor:
        want = f"{minor[0]}.{minor[1]}"
        print(
            f"refusing: version {raw!r} does not belong to the {want} line "
            f"({args.branch})",
            file=sys.stderr,
        )
        return EXIT_REFUSED

    patches = tags_on_line(tags, minor)
    if not patches:
        # A line with no tags has never been released, so the version it
        # carries -- normally X.Y.0 from the minor cut -- has not shipped
        # either. Computing X.Y.1 here would skip X.Y.0 on PyPI with nothing
        # failing. The .0 release is the manual cut's job; refuse until it is
        # done. A deleted tag does not land here: the line's earlier tags remain.
        print(
            f"refusing: no {TAG_PREFIX}{minor[0]}.{minor[1]}.* tag exists yet, so "
            f"{raw} has not been released; push {TAG_PREFIX}{raw} by hand first",
            file=sys.stderr,
        )
        return EXIT_REFUSED

    version = compute_next(current, patches)

    # The mirrors do not vote on the version; a mirror that had drifted from
    # pyproject.toml is healed by the rewrite. Said on stderr so the run log
    # shows it, while stdout stays the bare version the workflow captures.
    for path, value in mirrors.items():
        if value != raw:
            print(
                f"note: {path} read {value!r}, syncing it to {version}", file=sys.stderr
            )

    if args.write:
        status = _write_all(paths, texts, project, version)
        if status != EXIT_OK:
            return status

    print(version)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
