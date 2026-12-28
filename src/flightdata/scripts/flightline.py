"""Make a flight line (.f3a box file) from ArduPilot bin logs.

The pilot and centre positions come from either:
    one log, with a switch held at the pilot position and then at the centre;
    two logs, one ending at each position;
    one log ending at the pilot position, and the heading the pilot faces.
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
from geometry import GPS

from flightdata import Flight, Origin

re_log_number = re.compile(r"(\d+)$")


def find_logs(folder: Path) -> list[Path]:
    return sorted(p for p in folder.glob("*") if p.suffix.lower() == ".bin")


def get_bin_from_number(folder: Path, number) -> Path:
    """The log whose name ends in this number, so 1 is 00000001.BIN and not 00000011.BIN."""
    matches = [
        p for p in find_logs(folder)
        if (m := re_log_number.search(p.stem)) and int(m.group(1)) == int(number)
    ]
    if len(matches) != 1:
        found = ", ".join(p.name for p in matches) or "none"
        raise FileNotFoundError(f"Looking for log {number} in '{folder}', found: {found}")
    return matches[0]


def get_log(folder: Path, name: str) -> Path:
    """A log given as a file name, a path or a log number."""
    if (folder / name).is_file():
        return folder / name
    if name.isdigit():
        return get_bin_from_number(folder, name)
    raise FileNotFoundError(f"Could not find log file: {name}")


def get_con_groups(log: Flight, channel: int) -> list[Flight]:
    """The periods of the log where the switch on this channel was on."""
    column = f"rcin_c{channel}"
    if column not in log.data.columns:
        raise ValueError(f"The log has no RC input channel {channel}")
    on = log.data.loc[log.data[column] >= 1500]
    groups = (on.time_flight.diff() > 1).cumsum()
    return [Flight(on.loc[groups == grp]) for grp in groups.unique()]


def end_position(log: Flight) -> GPS:
    pos = log.pos.dropna()
    if len(pos) == 0:
        raise ValueError("There is no GPS position to take from the log")
    return GPS(*pos.iloc[-1])


def box_from_log(log: Flight, channel: int) -> Origin:
    groups = get_con_groups(log, channel)
    if len(groups) < 2:
        raise ValueError(
            f"Channel {channel} was switched on {len(groups)} time(s). Switch it on at the "
            "pilot position, off, then on again at the centre. Use -i for another channel."
        )
    return Origin.from_points("new", end_position(groups[0]), end_position(groups[1]))


def box_from_logs(pilot: Flight, centre: Flight) -> Origin:
    return Origin.from_points("new", end_position(pilot), end_position(centre))


def create_flightline(args: argparse.Namespace) -> tuple[Origin, str]:
    logdir = Path(args.logdir)

    if args.pilot is None:
        logs = find_logs(logdir)
        if not logs:
            raise FileNotFoundError(f"No bin logs in '{logdir}'")
        plog = logs[0]
    else:
        plog = get_log(logdir, args.pilot)

    print(f"Pilot position log: {plog}")
    pilot = Flight.from_log(plog)

    if args.centre is not None:
        clog = get_log(logdir, args.centre)
        print(f"Centre position log: {clog}")
        box = box_from_logs(pilot, Flight.from_log(clog))
    elif args.direction is not None:
        box = Origin("new", end_position(pilot), np.radians(args.direction))
    else:
        box = box_from_log(pilot, args.input)

    return box, plog.stem


def parse_args(args):
    parser = argparse.ArgumentParser(description="A tool for creating a flightline .f3a file from bin logs")
    parser.add_argument("-l", "--logdir", default="", help="folder to look for logs in, defaults to the current folder")
    parser.add_argument("-p", "--pilot", default=None, help="log file or log number for the pilot position, defaults to the first log")
    parser.add_argument("-c", "--centre", default=None, help="log file or log number for the centre position, if it is in a second log")
    parser.add_argument("-d", "--direction", type=float, default=None, help="heading the pilot faces in degrees from north, instead of a centre position")
    parser.add_argument("-i", "--input", type=int, default=6, help="channel switched on at the pilot and then the centre position, defaults to 6")
    return parser.parse_args(args)


def main():
    args = parse_args(sys.argv[1:])
    try:
        box, name = create_flightline(args)
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(str(e))
    out = Path(args.logdir) / f"box_{name}.f3a"
    box.to_f3a_zone(out)
    print(f"Pilot at {box.lat:.6f}, {box.long:.6f}, facing {np.degrees(box.heading) % 360:.0f} degrees")
    print(f"Written {out}")


if __name__ == "__main__":
    main()
