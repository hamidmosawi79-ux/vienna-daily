"""Day or night per clip (Stage 6): from the capture time and the sun at the place of filming.

Capture time: the DJI file name (`DJI_YYYYMMDDhhmmss_...`, the camera's local time, taken as
the configured time zone); without one, the container's creation_time (ISO 8601; a time
without an offset is UTC, as QuickTime stores it). Neither: "unknown" (never used in a plan).

Sunrise and sunset: the NOAA solar position approximation (within about two minutes at
Vienna's latitude), with the standard 0.833 degree refraction + sun radius correction.
Day = from sunrise - margin to sunset + margin (the twilight right after sunset still counts
as day); everything else is night. One plan never mixes day and night shots.
"""

from __future__ import annotations

import datetime as dt
import math
import re
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from vienna_daily.contracts.clip import ClipRecord
from vienna_daily.scenes.settings import Daylight

TimeOfDay = Literal["day", "night", "unknown"]
_DJI_NAME = re.compile(r"^DJI_(\d{14})(?:_|\.)", re.IGNORECASE)


def capture_time(clip: ClipRecord, zone: ZoneInfo) -> dt.datetime | None:
    """When the clip was filmed (aware, in `zone`), or None when nothing says so."""
    match = _DJI_NAME.match(Path(clip.path).name)
    if match is not None:
        try:
            return dt.datetime.strptime(match[1], "%Y%m%d%H%M%S").replace(tzinfo=zone)
        except ValueError:
            pass  # not a real date: try the metadata
    stamp = clip.info.creation_time if clip.info is not None else ""
    if not stamp:
        return None
    try:
        when = dt.datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    except ValueError:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=dt.UTC)
    return when.astimezone(zone)


def sun_times(day: dt.date, latitude: float, longitude: float, zone: ZoneInfo) -> tuple[
    dt.datetime, dt.datetime
]:  # fmt: skip
    """(sunrise, sunset) of `day` at the place, in `zone`."""
    g = 2 * math.pi / 365 * (day.timetuple().tm_yday - 1)
    eqtime = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g)
                       - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))  # fmt: skip
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g)
            - 0.006758 * math.cos(2 * g) + 0.000907 * math.sin(2 * g)
            - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))  # fmt: skip
    lat = math.radians(latitude)
    cos_ha = math.cos(math.radians(90.833)) / (math.cos(lat) * math.cos(decl)) - math.tan(
        lat
    ) * math.tan(decl)
    hour_angle = math.degrees(math.acos(max(-1.0, min(1.0, cos_ha))))
    midnight = dt.datetime(day.year, day.month, day.day, tzinfo=dt.UTC)
    rise = midnight + dt.timedelta(minutes=720 - 4 * (longitude + hour_angle) - eqtime)
    sets = midnight + dt.timedelta(minutes=720 - 4 * (longitude - hour_angle) - eqtime)
    return rise.astimezone(zone), sets.astimezone(zone)


def time_of_day(clip: ClipRecord, daylight: Daylight) -> TimeOfDay:
    """Day, night or unknown (no capture time) for one clip."""
    zone = ZoneInfo(daylight.timezone)
    when = capture_time(clip, zone)
    if when is None:
        return "unknown"
    rise, sets = sun_times(when.date(), daylight.latitude, daylight.longitude, zone)
    margin = dt.timedelta(minutes=daylight.margin_minutes)
    return "day" if rise - margin <= when <= sets + margin else "night"
