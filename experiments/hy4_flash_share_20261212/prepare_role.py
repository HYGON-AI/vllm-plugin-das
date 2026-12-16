#!/usr/bin/env python3
"""List archived runtimes or create an isolated, exact-revision worktree."""

import argparse
import json
from pathlib import Path
import subprocess


DIRECTORY = Path(__file__).resolve().parent
REPOSITORY = DIRECTORY.parents[1]


def git(*args):
    return subprocess.run(
        ["git", "-C", str(REPOSITORY), *args],
        check=True, text=True, capture_output=True,
    ).stdout.strip()


def check(roles):
    for name, role in roles.items():
        commit = role["commit"]
        if git("rev-parse", commit + "^{commit}") != commit:
            raise ValueError(f"Invalid snapshot: {name}")
        git("merge-base", "--is-ancestor", commit, "HEAD")


def main():
    roles = json.loads((DIRECTORY / "roles.json").read_text())["roles"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", nargs="?", choices=roles)
    parser.add_argument("destination", nargs="?", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if (args.role is None) != (args.destination is None):
        parser.error("Provide both a role and a new destination, or neither.")
    try:
        check(roles)
        if args.role is None:
            for name, role in roles.items():
                print(f"{name:20} {role['commit']}  {role['topology']}")
            if args.check:
                print("All role commits are present and reachable from this branch.")
            return
        destination = args.destination.expanduser().resolve()
        if destination.exists():
            parser.error("Destination already exists; nothing will be overwritten.")
        commit = roles[args.role]["commit"]
        git("worktree", "add", "--detach", str(destination), commit)
        print(f"Created {args.role} at {destination}, commit {commit}")
        print("No packages installed, no services started, no existing branches changed.")
        print("In the separate runtime environment for this role, install:")
        print(f"python3 -m pip install --no-deps --no-build-isolation -e {destination / 'adapter_extension'}")
    except (subprocess.CalledProcessError, ValueError) as error:
        parser.exit(1, f"{getattr(error, 'stderr', None) or str(error)}\n")


if __name__ == "__main__":
    main()
