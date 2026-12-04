#!/usr/bin/env python3
"""Compute and write the next patch version for a bloqade-lanes release line.

Used by .github/workflows/release-tag.yml. Kept as a script with unit tests
rather than inline YAML because the version arithmetic is the part of the
release pipeline that can ship a wrong version rather than failing loudly.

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

Standard library only, and deliberately no TOML parser: tomllib is 3.11+ while
this project supports 3.10, and pulling in tomlkit for a few dozen lines of
text handling is not worth a dependency. Operating on raw text also preserves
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

VERSION_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")


def parse_version(text: str) -> tuple[int, int, int] | None:
    """Parse a bare X.Y.Z version. Returns None for anything else.

    None means "refuse", not "error": a -dev suffix is a legitimate state for a
    branch to be in, it just is not one this tool will compute a release from.
    """
    match = VERSION_RE.match(text.strip())
    if match is None:
        return None
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def branch_minor(branch: str) -> tuple[int, int] | None:
    """Extract (major, minor) from a release branch name, else None."""
    match = BRANCH_RE.match(branch.strip())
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


# ----------------------------------------------------------------------------

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_REFUSED = 2


def _read_tags(source: str) -> list[str]:
    if source == "-":
        return sys.stdin.read().split()
    out = subprocess.run(
        ["git", "tag", "--list", f"{TAG_PREFIX}*"],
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", required=True, help="e.g. release-0-13")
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

    minor = branch_minor(args.branch)
    if minor is None:
        print(f"refusing: {args.branch!r} is not a release branch", file=sys.stderr)
        return EXIT_REFUSED

    paths = {
        name: os.path.join(args.root, name)
        for name in ("pyproject.toml", "Cargo.toml", "uv.lock")
    }
    try:
        pyproject = _read(paths["pyproject.toml"])
        cargo = _read(paths["Cargo.toml"])
        lock = _read(paths["uv.lock"])
        raw = read_version(pyproject)
        name = read_project_name(pyproject)
        # Located now, not just at write time, so a missing field fails before
        # anything is computed -- and on a run without --write too.
        mirrors = {
            "Cargo.toml": read_cargo_version(cargo),
            "uv.lock": read_lock_version(lock, name),
        }
        tags = _read_tags(args.tags_from)
    except (OSError, ValueError, subprocess.CalledProcessError) as err:
        # CalledProcessError stringifies to the exit status alone, so git's own
        # "fatal: not a git repository" would be lost. Exit 1 makes the workflow
        # open an issue; the status number by itself does not say what to fix.
        detail = (getattr(err, "stderr", "") or "").strip()
        print(f"error: {err}" + (f": {detail}" if detail else ""), file=sys.stderr)
        return EXIT_ERROR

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

    version = compute_next(current, tags_on_line(tags, minor))

    # The mirrors do not vote on the version; a mirror that had drifted from
    # pyproject.toml is healed by the rewrite. Said on stderr so the run log
    # shows it, while stdout stays the bare version the workflow captures.
    for path, value in mirrors.items():
        if value != raw:
            print(
                f"note: {path} read {value!r}, syncing it to {version}", file=sys.stderr
            )

    if args.write:
        # All three texts are built before any file is touched, so a failure
        # here cannot leave the tree half-bumped.
        updated = {
            "pyproject.toml": write_version(pyproject, version),
            "Cargo.toml": write_cargo_version(cargo, version),
            "uv.lock": write_lock_version(lock, name, version),
        }
        try:
            for path, text in updated.items():
                _write(paths[path], text)
        except OSError as err:
            print(f"error: {err}", file=sys.stderr)
            return EXIT_ERROR

    print(version)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
