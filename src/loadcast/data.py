"""Smart-meter panel of the 300 households labelled ``standard``.

Source: P. Mascherbauer and D. Harringer, MODERATE training dataset, Zenodo
record 20525554, doi:10.5281/zenodo.20525554 (CC BY 4.0). The file
``fluvius_wide_format.csv`` holds 8760 hourly readings in kWh for 2022 (UTC
timestamps, one column per household), ``fluvius_indicators.csv`` the label
of each household.

The panel is indexed by local day (Europe/Brussels), local hour and household.
The file starts at 01:00 local time on 1 January 2022 and ends at 00:00 on
1 January 2023; both partial days are dropped, which leaves
the 364 days 2 January to 31 December. On 27 March (23 hours) the missing
02:00 reading is the mean of the 01:00 and 03:00 readings; on 30 October
(25 hours) the two 02:00 readings are averaged.

Every CSV entry is converted to the nearest double. The default parser of
pandas 2 is not correctly rounded: about 1.4 million entries of the file differ
from the nearest double in the last bits, and the entry 0.006500000000000001
(household 961, 5 April 2022, 11:00 UTC) is read below 0.0065. Under pandas 2
the file is therefore read with ``float_precision="round_trip"``; pandas 3
parses correctly by default and deprecates that option. The panel is the same
bit for bit under pandas 2.3.3 and 3.1.2.
"""
from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

URL = "https://zenodo.org/api/records/20525554/files/{name}/content"
MD5 = {
    "fluvius_wide_format.csv": "de0b994d06db7030082d965dc0e9d6db",
    "fluvius_indicators.csv": "c8b75c3ef5a8163a50892597abe84c96",
}
LABEL = "standard"
HOUSEHOLDS = 300
FIRST_DAY = "2022-01-02"
DAYS = 364
PANEL_SHA256 = "9a38d5655b0af9e1d4370bd645e48e60f2bf6ba4000f03b413083fe564a5cdea"


@dataclass(frozen=True)
class Panel:
    """Hourly consumption ``kwh[day, hour, household]`` with local dates ``days`` (ISO strings)."""

    home_ids: np.ndarray
    days: np.ndarray
    kwh: np.ndarray

    def save(self, path: Path) -> None:
        np.savez_compressed(path, home_ids=self.home_ids, days=self.days, kwh=self.kwh)

    @classmethod
    def load(cls, path: Path) -> "Panel":
        with np.load(path) as d:
            return cls(d["home_ids"], d["days"], d["kwh"])

    def sha256(self) -> str:
        return hashlib.sha256(np.ascontiguousarray(self.kwh, dtype="<f8").tobytes()).hexdigest()

    def day_index(self, day: str) -> int:
        return int(np.searchsorted(self.days, day))


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(directory: Path) -> None:
    """Fetch both files from Zenodo unless a copy with the right MD5 is present."""
    directory.mkdir(parents=True, exist_ok=True)
    for name, expected in MD5.items():
        target = directory / name
        if target.exists() and md5(target) == expected:
            continue
        partial = target.with_suffix(".part")
        urllib.request.urlretrieve(URL.format(name=name), partial)
        if md5(partial) != expected:
            partial.unlink()
            raise ValueError(f"{name}: checksum mismatch")
        partial.replace(target)


def to_local_days(local_index, values: np.ndarray) -> tuple[list[str], np.ndarray]:
    """Reshape hourly rows with tz-aware local timestamps into complete days of 24 hours.

    Days cut off at either end of the series (first hour not 0 or last hour not
    23) are dropped. A day with 23 hours gets the missing hour as the mean of
    its neighbours; a day with 25 hours has its repeated hour averaged.
    """
    dates = np.asarray(local_index.strftime("%Y-%m-%d"))
    hours = np.asarray(local_index.hour)
    days, blocks = [], []
    for day in np.unique(dates):
        rows = dates == day
        h, v = hours[rows], values[rows]
        if h[0] != 0 or h[-1] != 23:
            continue
        block = np.empty((24, values.shape[1]))
        for hour in range(24):
            same = h == hour
            if same.any():
                block[hour] = v[same].mean(axis=0)
        missing = sorted(set(range(24)) - set(h.tolist()))
        if len(missing) > 1:
            raise ValueError(f"{day}: unexpected hours {h.tolist()}")
        for hour in missing:
            block[hour] = 0.5 * (block[hour - 1] + block[hour + 1])
        days.append(day)
        blocks.append(block)
    return days, np.stack(blocks)


def build_panel(directory: Path) -> Panel:
    """Read the two checked files and return the panel described in the module docstring."""
    import pandas as pd

    for name, expected in MD5.items():
        if md5(directory / name) != expected:
            raise ValueError(f"{name}: checksum mismatch")
    labels = pd.read_csv(directory / "fluvius_indicators.csv")
    ids = sorted(labels.loc[labels["label"].eq(LABEL), "EAN_ID"].astype(int).tolist())
    if len(ids) != HOUSEHOLDS:
        raise ValueError(f"expected {HOUSEHOLDS} {LABEL} households, found {len(ids)}")
    columns = [str(i) for i in ids]
    exact = {"float_precision": "round_trip"} if int(pd.__version__.split(".")[0]) < 3 else {}
    raw = pd.read_csv(directory / "fluvius_wide_format.csv", usecols=["datetime"] + columns, **exact)
    values = raw[columns].to_numpy(dtype=np.float64)
    if not (np.isfinite(values).all() and (values >= 0).all()):
        raise ValueError("invalid readings")
    utc = pd.DatetimeIndex(pd.to_datetime(raw["datetime"], utc=True))
    if not (utc.is_monotonic_increasing and (utc[1:] - utc[:-1] == pd.Timedelta(hours=1)).all()):
        raise ValueError("timestamps are not consecutive hours")
    days, kwh = to_local_days(utc.tz_convert("Europe/Brussels"), values)
    if len(days) != DAYS or days[0] != FIRST_DAY:
        raise ValueError(f"unexpected set of days: {days[0]} .. {days[-1]} ({len(days)})")
    return Panel(np.asarray(ids, dtype=np.int64), np.asarray(days), kwh)
