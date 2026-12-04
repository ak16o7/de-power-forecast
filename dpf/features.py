"""Solar geometry for the intraday model."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import UTC

DE_CENTER = (51.2, 10.4)


def cos_zenith(times: pd.DatetimeIndex, lat: float, lon: float) -> np.ndarray:
    """Cosine of the solar zenith angle (NOAA approximation, good to a few tenths of a degree)."""
    t = times.tz_convert(UTC)
    hour = t.hour + t.minute / 60
    g = 2 * np.pi / 365 * (t.dayofyear - 1 + (hour - 12) / 24)
    eqtime = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                       - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    ha = np.radians((hour * 60 + eqtime + 4 * lon) / 4 - 180)
    la = np.radians(lat)
    return np.asarray(np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha))


def clear_sky_ghi(cz: np.ndarray) -> np.ndarray:
    """Haurwitz clear-sky global horizontal irradiance, W/m2."""
    cz = np.clip(cz, 0, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(cz > 0.01, 1098 * cz * np.exp(-0.057 / np.maximum(cz, 0.01)), 0.0)
