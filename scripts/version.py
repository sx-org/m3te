#!/usr/bin/env python3
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from typing import NoReturn

ROOT = Path(__file__).resolve().parent.parent
TAG = re.compile(r'v(\d+)\.(\d+)\.(\d+)')
VERSION = re.compile(r'(\d+)\.(\d+)\.(\d+)')
INITIAL_VERSION = '2.0.0'

USAGE = '''Usage:
  python3 scripts/version.py next
  python3 scripts/version.py code <major.minor.patch>

Commands:
  next                      Print the next release version and build number.
  code <major.minor.patch>  Print the build number (major * 10000 + minor * 100 + patch).
'''


def usage() -> NoReturn:
    sys.stderr.write(USAGE)
    sys.exit(2)


def stop(message: str) -> NoReturn:
    print(message, file=sys.stderr)
    sys.exit(1)


def git(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        ['git', *args],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if check and result.returncode != 0:
        detail = result.stderr.strip() or f'exit {result.returncode}'
        stop(f'git {" ".join(args)} failed: {detail}')
    return result


def build_number(version: str) -> int:
    match = VERSION.fullmatch(version)
    if match is None:
        stop(f'Invalid version "{version}". Use <major>.<minor>.<patch>.')
    major, minor, patch = (int(part) for part in match.groups())
    return major * 10000 + minor * 100 + patch


def latest_released_tag() -> tuple[int, int, int] | None:
    if git('remote', 'get-url', 'origin', check=False).returncode == 0:
        git('fetch', '--quiet', '--tags', 'origin', 'master', check=False)

    if git('rev-parse', '--verify', '--quiet', 'refs/remotes/origin/master', check=False).returncode == 0:
        ref = 'origin/master'
    else:
        ref = 'HEAD'

    tagged: dict[str, list[tuple[int, int, int]]] = {}
    refs = git('for-each-ref', '--format=%(refname:strip=2) %(objectname) %(*objectname)', 'refs/tags').stdout
    for line in refs.splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        name = parts[0]
        commit = parts[-1]
        match = TAG.fullmatch(name)
        if match is not None:
            tagged.setdefault(commit, []).append(tuple(int(part) for part in match.groups()))

    commits = git('rev-list', '--first-parent', ref).stdout.splitlines()
    for commit in commits:
        if commit in tagged:
            return max(tagged[commit])
    return None


def next_version() -> tuple[str, int]:
    latest = latest_released_tag()
    if latest is None:
        return INITIAL_VERSION, build_number(INITIAL_VERSION)
    major, minor, patch = latest
    version = f'{major}.{minor}.{patch + 1}'
    return version, build_number(version)


def main() -> None:
    args = sys.argv[1:]
    if args in (['-h'], ['--help']):
        sys.stdout.write(USAGE)
        return
    if args == ['next']:
        version, code = next_version()
        print(version, code)
        return
    if len(args) == 2 and args[0] == 'code':
        print(build_number(args[1]))
        return
    usage()


if __name__ == '__main__':
    main()
