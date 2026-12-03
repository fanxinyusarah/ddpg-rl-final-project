"""Apply the GitHub report to an Overleaf checkout without discarding online edits."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import sys

STATE_FILE = "ddpg_sync_state.json"
MAIN_DOCUMENT = "main.tex"


def checked_path(root, name):
    path = PurePosixPath(name)
    if str(path) != name or path.is_absolute() or not path.parts or name == STATE_FILE:
        raise ValueError(f"Invalid report path: {name!r}")
    current = root
    for part in path.parts:
        if part in (".", "..") or part.casefold() == ".git" or "\\" in part:
            raise ValueError(f"Invalid report path: {name!r}")
        current = current / part
        if current.is_symlink():
            raise ValueError(f"Report path is a symbolic link: {name}")
    return current


def digest(file):
    if not file.exists():
        return None
    if not file.is_file():
        raise ValueError(f"Expected a regular report file: {file.name}")
    return hashlib.sha256(file.read_bytes()).hexdigest()


def synchronize(source, project):
    desired = {}
    for file in sorted(source.rglob("*")):
        name = file.relative_to(source).as_posix()
        path = checked_path(source, name)
        if not path.is_dir():
            desired[name] = digest(path)
    if MAIN_DOCUMENT not in desired:
        raise ValueError(f"Report folder must include {MAIN_DOCUMENT}.")

    state = project / STATE_FILE
    if state.is_symlink():
        raise ValueError("Sync state is a symbolic link.")
    if state.exists():
        previous = json.loads(state.read_text(encoding="utf-8"))
        if not isinstance(previous, dict) or MAIN_DOCUMENT not in previous or any(
            not isinstance(checksum, str) or not re.fullmatch("[0-9a-f]{64}", checksum)
            for checksum in previous.values()
        ):
            raise ValueError("Invalid sync state. Check the last successful report sync.")
    else:
        # First run must match the live snapshot before it may manage any file.
        previous = desired

    conflicts = []
    for name in sorted(previous.keys() | desired.keys()):
        live = digest(checked_path(project, name))
        if live != previous.get(name) and live != desired.get(name):
            conflicts.append(name)

    if conflicts:
        print("These Overleaf files differ from the last synced copy:", file=sys.stderr)
        for name in conflicts:
            print(f"  {name}", file=sys.stderr)
        print("Review the versions and merge the Overleaf edits into report/ before syncing.", file=sys.stderr)
        return 1

    for name in previous.keys() - desired.keys():
        checked_path(project, name).unlink(missing_ok=True)
    for name, checksum in desired.items():
        target = checked_path(project, name)
        if digest(target) != checksum:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(checked_path(source, name), target)

    state.write_text(json.dumps(desired, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(synchronize(Path(sys.argv[1]), Path(sys.argv[2])))
