"""Day / night per clip: capture time and Vienna's sunrise / sunset."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from test_scenes_analysis import clip_record

from vienna_daily.contracts.clip import ClipRecord
from vienna_daily.scenes.daylight import capture_time, sun_times, time_of_day
from vienna_daily.scenes.settings import Daylight, ScenesConfigError, parse_scenes_settings

VIENNA = ZoneInfo("Europe/Vienna")
DAYLIGHT = Daylight()


def named(name: str, creation_time: str = "") -> ClipRecord:
    record = clip_record(Path("p.mp4"), path=f"E:/used/{name}", name=name)
    assert record.info is not None
    return record.model_copy(
        update={"info": record.info.model_copy(update={"creation_time": creation_time})}
    )


@pytest.mark.parametrize(
    ("day", "sunrise", "sunset"),
    [  # the Julian-date sunrise equation (Wikipedia) gives these, within a minute
        (dt.date(2026, 6, 21), "04:53", "20:58"),
        (dt.date(2026, 12, 21), "07:42", "16:02"),
        (dt.date(2026, 11, 4), "06:43", "16:32"),
    ],
)
def test_sun_times_in_vienna(day: dt.date, sunrise: str, sunset: str) -> None:
    rise, sets = sun_times(day, DAYLIGHT.latitude, DAYLIGHT.longitude, VIENNA)
    for got, want in ((rise, sunrise), (sets, sunset)):
        expected = dt.datetime.combine(day, dt.time.fromisoformat(want), VIENNA)
        assert abs((got - expected).total_seconds()) <= 180


def test_capture_time_from_the_name_then_the_metadata() -> None:
    when = capture_time(named("DJI_20261104184633_0005_D.MP4"), VIENNA)
    assert when == dt.datetime(2026, 11, 4, 18, 46, 33, tzinfo=VIENNA)
    utc = named("clip.mp4", "2026-11-12T09:00:00.000000Z")
    assert capture_time(utc, VIENNA) == dt.datetime(2026, 11, 12, 10, 0, tzinfo=VIENNA)
    naive = named("DJI_20261399999999_0001_D.MP4", "2026-11-12T09:00:00")  # bad name date
    assert capture_time(naive, VIENNA) == dt.datetime(2026, 11, 12, 10, 0, tzinfo=VIENNA)
    assert capture_time(named("clip.mp4"), VIENNA) is None
    assert capture_time(named("clip.mp4", "yesterday"), VIENNA) is None


def test_time_of_day_with_the_margin() -> None:
    # 2026-12-01: sunset about 16:02; the margin keeps day until about 16:32
    assert time_of_day(named("DJI_20261201092200_0004_D.MP4"), DAYLIGHT) == "day"
    assert time_of_day(named("DJI_20261201162000_0001_D.MP4"), DAYLIGHT) == "day"
    assert time_of_day(named("DJI_20261201164500_0001_D.MP4"), DAYLIGHT) == "night"
    assert time_of_day(named("DJI_20261106182003_0007_D_clip1.mp4"), DAYLIGHT) == "night"
    assert time_of_day(named("DJI_20261201070500_0001_D.MP4"), DAYLIGHT) == "day"
    assert time_of_day(named("DJI_20261201063000_0001_D.MP4"), DAYLIGHT) == "night"
    assert time_of_day(named("clip.mp4"), DAYLIGHT) == "unknown"


def test_an_unknown_timezone_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown timezone"):
        Daylight(timezone="Mars/Olympus")
    with pytest.raises(ScenesConfigError, match="plan"):
        parse_scenes_settings({"daylight": {"plan": "dusk"}})
