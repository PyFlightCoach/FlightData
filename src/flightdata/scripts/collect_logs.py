"""Copy flight logs from a memory card into dated folders.

The card is only ever read: nothing on it is changed or removed, and no file
already in the destination is overwritten.
"""

import argparse
import filecmp
import os
import shutil
from datetime import datetime
from pathlib import Path

# How much of the start, middle and end of two logs of the same size is compared.
SAMPLE = 1 << 20

# A flight controller without a clock stamps its files 1980.
EARLIEST_DATE = datetime(2010, 1, 1)


def find_logs(folder: Path) -> list[Path]:
    return sorted(
        p for p in folder.rglob("*") if p.suffix.lower() == ".bin" and p.is_file()
    )


def folder_name(log: Path) -> str:
    date = datetime.fromtimestamp(log.stat().st_mtime)
    return date.strftime("%Y_%m_%d") if date >= EARLIEST_DATE else "no_date"


def same_log(a: Path, b: Path, full: bool = False) -> bool:
    """Whether two files hold the same log.

    Reading whole logs off a card is slow, so unless full is set only the size
    and a block at the start, middle and end are compared. These are full of
    microsecond timestamps, which two different logs do not share.
    """
    size = a.stat().st_size
    if size != b.stat().st_size:
        return False
    if full or size <= 3 * SAMPLE:
        return filecmp.cmp(a, b, shallow=False)
    with open(a, "rb") as fa, open(b, "rb") as fb:
        for start in (0, (size - SAMPLE) // 2, size - SAMPLE):
            fa.seek(start)
            fb.seek(start)
            if fa.read(SAMPLE) != fb.read(SAMPLE):
                return False
    return True


def find_copy(log: Path, folder: Path, full: bool = False) -> Path | None:
    """A copy of log in folder, whatever it is now called."""
    if not folder.is_dir():
        return None
    return next(
        (p for p in find_logs(folder) if same_log(log, p, full)), None
    )


def free_name(folder: Path, name: str) -> Path:
    """folder/name, or with _2, _3... added if a different log already has it."""
    target = folder / name
    i = 2
    while target.exists():
        target = folder / f"{Path(name).stem}_{i}{Path(name).suffix}"
        i += 1
    return target


def copy_log(log: Path, target: Path):
    """Copy through a temporary file, so a pulled card leaves no half log behind."""
    part = target.with_name(target.name + ".part")
    try:
        shutil.copy2(log, part)
        if not filecmp.cmp(log, part, shallow=False):
            raise OSError(f"the copy of {log} does not match it")
        part.rename(target)
    finally:
        part.unlink(missing_ok=True)


def collect(source: Path, dest: Path, subfolder: bool = True, dry_run: bool = False, full: bool = False):
    """Copy every log under source into dest. Returns (copied, skipped, failed)."""
    copied, skipped, failed = [], [], []
    logs = find_logs(source)
    if not source.resolve().is_relative_to(dest.resolve()):
        # the destination may be inside the source, don't collect from it
        logs = [p for p in logs if not p.resolve().is_relative_to(dest.resolve())]

    for log in logs:
        try:
            if log.stat().st_size == 0:
                print(f"empty, not copied: {log}")
                skipped.append(log)
                continue
            folder = dest / folder_name(log) if subfolder else dest
            existing = find_copy(log, folder, full)
            if existing:
                print(f"already have {log} as {existing}")
                skipped.append(log)
                continue
            target = free_name(folder, log.name)
            print(f"{'would copy' if dry_run else 'copying'} {log} to {target}")
            if not dry_run:
                folder.mkdir(parents=True, exist_ok=True)
                copy_log(log, target)
            copied.append(target)
        except OSError as e:
            print(f"FAILED to copy {log}: {e}")
            failed.append(log)
    return copied, skipped, failed


def parse_args(args=None):
    parser = argparse.ArgumentParser(description="A tool to collect logs from a memory card")
    parser.add_argument("-f", "--folder", default="/media/", help="folder to get logs from, defaults to /media/")
    parser.add_argument("-o", "--output", default=os.environ.get("FLIGHT_LOG_DIR", "."), help="folder to save logs to, defaults to $FLIGHT_LOG_DIR or the current folder")
    parser.add_argument("-s", "--subfolder", default=True, action=argparse.BooleanOptionalAction, help="Create a subfolder for each date, defaults to True")
    parser.add_argument("-n", "--dry-run", action="store_true", help="only show what would be copied")
    parser.add_argument("--full", action="store_true", help="read saved logs in full when checking whether a log is already there")
    return parser.parse_args(args)


def main():
    args = parse_args()
    source = Path(args.folder)
    if not source.is_dir():
        raise SystemExit(f"No such folder: {source}")

    copied, skipped, failed = collect(source, Path(args.output), args.subfolder, args.dry_run, args.full)

    if not (copied or skipped or failed):
        print(f"No logs found under {source}. Is the card mounted?")
    else:
        print(f"{len(copied)} {'to copy' if args.dry_run else 'copied'}, {len(skipped)} skipped, {len(failed)} failed")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
