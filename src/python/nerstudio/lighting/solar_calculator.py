from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict
from datetime import datetime, timedelta
import numpy as np


@dataclass
class SunPosition:
    azimuth: float
    elevation: float
    direction: np.ndarray
    color_temperature: float
    intensity: float
    color: np.ndarray
    is_daytime: bool
    solar_noon_elevation: float = 0.0
    sunrise_time: float = 6.0
    sunset_time: float = 18.0


@dataclass
class SunTrajectoryPoint:
    hour: float
    azimuth: float
    elevation: float
    color_temperature: float
    intensity: float
    color: np.ndarray


class SolarCalculator:
    DEG = math.pi / 180.0
    RAD = 180.0 / math.pi

    def __init__(self, latitude: float = 39.9042, longitude: float = 116.4074,
                 timezone_offset: float = 8.0):
        self.latitude = latitude
        self.longitude = longitude
        self.timezone_offset = timezone_offset

    def set_location(self, lat: float, lon: float, tz: float = 8.0):
        self.latitude = lat
        self.longitude = lon
        self.timezone_offset = tz

    def _julian_day(self, year: int, month: int, day: int) -> float:
        if month <= 2:
            year -= 1
            month += 12
        A = int(year / 100)
        B = 2 - A + int(A / 4)
        return int(365.25 * (year + 4716)) + int(30.6001 * (month + 1)) + day + B - 1524.5

    def _solar_parameters(self, jd: float) -> Tuple[float, float, float]:
        n = jd - 2451545.0
        L = (280.460 + 0.9856474 * n) % 360
        g = (357.528 + 0.9856003 * n) % 360
        g_rad = g * self.DEG
        lambda_sun = L + 1.915 * math.sin(g_rad) + 0.020 * math.sin(2 * g_rad)
        lambda_sun = lambda_sun % 360
        epsilon = 23.439 - 0.0000004 * n
        lambda_rad = lambda_sun * self.DEG
        epsilon_rad = epsilon * self.DEG
        ra = math.atan2(math.cos(epsilon_rad) * math.sin(lambda_rad), math.cos(lambda_rad)) * self.RAD
        dec = math.asin(math.sin(epsilon_rad) * math.sin(lambda_rad)) * self.RAD
        return ra, dec, n

    def compute_sun_position(self, year: int, month: int, day: int,
                              hour: float) -> SunPosition:
        jd = self._julian_day(year, month, day)
        ra, dec, n = self._solar_parameters(jd)

        dec_rad = dec * self.DEG
        lat_rad = self.latitude * self.DEG

        GMST = (280.46061837 + 360.98564736629 * n + 0.000387933 * n * n) % 360
        LMST = (GMST + self.longitude) % 360
        LMST_rad = LMST * self.DEG
        ra_rad = ra * self.DEG

        HA = LMST_rad - ra_rad
        if HA > math.pi:
            HA -= 2 * math.pi
        elif HA < -math.pi:
            HA += 2 * math.pi

        sin_alt = (math.sin(lat_rad) * math.sin(dec_rad) +
                   math.cos(lat_rad) * math.cos(dec_rad) * math.cos(HA))
        elevation = math.asin(max(-1, min(1, sin_alt))) * self.RAD

        cos_az = (math.sin(dec_rad) - math.sin(lat_rad) * sin_alt) / (
            math.cos(lat_rad) * math.cos(math.asin(max(-1, min(1, sin_alt)))) + 1e-10
        )
        cos_az = max(-1, min(1, cos_az))
        azimuth = math.acos(cos_az) * self.RAD
        if math.sin(HA) > 0:
            azimuth = 360 - azimuth

        is_daytime = elevation > -0.833

        effective_elev = max(elevation, -5)
        ct = self._color_temperature(effective_elev)
        intensity = self._intensity(effective_elev)
        color = self._color_from_ct(ct)

        direction = self._azimuth_elevation_to_direction(azimuth, elevation)

        solar_noon_ha = 0
        solar_noon_elev = math.asin(
            math.sin(lat_rad) * math.sin(dec_rad) +
            math.cos(lat_rad) * math.cos(dec_rad)
        ) * self.RAD

        cos_ha_rise = -math.tan(lat_rad) * math.tan(dec_rad)
        cos_ha_rise = max(-1, min(1, cos_ha_rise))
        ha_rise = math.acos(cos_ha_rise) * self.RAD / 15.0
        noon_utc = (ra - GMST) % 360 / 15.0
        sunrise = noon_utc - ha_rise + self.timezone_offset
        sunset = noon_utc + ha_rise + self.timezone_offset
        sunrise = sunrise % 24
        sunset = sunset % 24

        return SunPosition(
            azimuth=azimuth,
            elevation=elevation,
            direction=direction,
            color_temperature=ct,
            intensity=intensity,
            color=color,
            is_daytime=is_daytime,
            solar_noon_elevation=solar_noon_elev,
            sunrise_time=sunrise,
            sunset_time=sunset,
        )

    def compute_day_trajectory(self, year: int, month: int, day: int,
                                step_minutes: int = 10) -> List[SunTrajectoryPoint]:
        points = []
        for minute in range(0, 24 * 60, step_minutes):
            hour = minute / 60.0
            pos = self.compute_sun_position(year, month, day, hour)
            points.append(SunTrajectoryPoint(
                hour=hour,
                azimuth=pos.azimuth,
                elevation=pos.elevation,
                color_temperature=pos.color_temperature,
                intensity=pos.intensity,
                color=pos.color,
            ))
        return points

    def _color_temperature(self, elevation: float) -> float:
        if elevation > 20:
            return 6500
        elif elevation > 10:
            t = (elevation - 10) / 10
            return 3500 + t * 3000
        elif elevation > 0:
            t = elevation / 10
            return 2000 + t * 1500
        elif elevation > -4:
            t = (elevation + 4) / 4
            return 1200 + t * 800
        else:
            return 1000

    def _intensity(self, elevation: float) -> float:
        if elevation > 30:
            return 1.0
        elif elevation > 0:
            return 0.3 + 0.7 * (elevation / 30.0)
        elif elevation > -5:
            return 0.05 + 0.25 * ((elevation + 5) / 5.0)
        else:
            return max(0.01, 0.02)

    def _color_from_ct(self, ct: float) -> np.ndarray:
        t = ct / 100.0
        if t <= 66:
            r = 255
        else:
            r = 329.698727446 * ((t - 60) ** -0.1332047592)
        if t <= 66:
            g = 99.4708025861 * math.log(max(1, t)) - 161.1195681661
        else:
            g = 288.1221695283 * ((t - 60) ** -0.0755148492)
        if t >= 66:
            b = 255
        elif t <= 19:
            b = 0
        else:
            b = 138.5177312231 * math.log(max(1, t - 10)) - 305.0447927307
        r = max(0, min(255, r)) / 255.0
        g = max(0, min(255, g)) / 255.0
        b = max(0, min(255, b)) / 255.0
        return np.array([r, g, b], dtype=np.float32)

    def _azimuth_elevation_to_direction(self, azimuth: float, elevation: float) -> np.ndarray:
        az_rad = azimuth * self.DEG
        el_rad = elevation * self.DEG
        x = math.cos(el_rad) * math.sin(az_rad)
        y = -math.sin(el_rad)
        z = -math.cos(el_rad) * math.cos(az_rad)
        return np.array([x, y, z], dtype=np.float32)
