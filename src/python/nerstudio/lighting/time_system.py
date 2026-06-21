from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple
from enum import Enum
import numpy as np

from .solar_calculator import SolarCalculator, SunPosition


class Season(Enum):
    SPRING = "spring"
    SUMMER = "summer"
    AUTUMN = "autumn"
    WINTER = "winter"


class WeatherType(Enum):
    CLEAR = "clear"
    CLOUDY = "cloudy"
    RAINY = "rainy"
    SNOWY = "snowy"


@dataclass
class SeasonConfig:
    leaf_color: np.ndarray
    leaf_density: float
    ground_cover_density: float
    ground_color: np.ndarray
    sky_tint: np.ndarray
    ambient_offset: float
    sun_intensity_multiplier: float


SEASON_CONFIGS: Dict[Season, SeasonConfig] = {
    Season.SPRING: SeasonConfig(
        leaf_color=np.array([0.4, 0.8, 0.3], dtype=np.float32),
        leaf_density=0.7,
        ground_cover_density=0.6,
        ground_color=np.array([0.35, 0.55, 0.25], dtype=np.float32),
        sky_tint=np.array([0.7, 0.85, 1.0], dtype=np.float32),
        ambient_offset=0.02,
        sun_intensity_multiplier=0.95,
    ),
    Season.SUMMER: SeasonConfig(
        leaf_color=np.array([0.2, 0.6, 0.15], dtype=np.float32),
        leaf_density=1.0,
        ground_cover_density=0.9,
        ground_color=np.array([0.25, 0.45, 0.15], dtype=np.float32),
        sky_tint=np.array([0.5, 0.75, 1.0], dtype=np.float32),
        ambient_offset=0.0,
        sun_intensity_multiplier=1.0,
    ),
    Season.AUTUMN: SeasonConfig(
        leaf_color=np.array([0.85, 0.55, 0.15], dtype=np.float32),
        leaf_density=0.4,
        ground_cover_density=0.3,
        ground_color=np.array([0.55, 0.4, 0.2], dtype=np.float32),
        sky_tint=np.array([0.85, 0.8, 0.75], dtype=np.float32),
        ambient_offset=0.03,
        sun_intensity_multiplier=0.85,
    ),
    Season.WINTER: SeasonConfig(
        leaf_color=np.array([0.5, 0.4, 0.3], dtype=np.float32),
        leaf_density=0.05,
        ground_cover_density=0.1,
        ground_color=np.array([0.85, 0.88, 0.9], dtype=np.float32),
        sky_tint=np.array([0.8, 0.85, 0.95], dtype=np.float32),
        ambient_offset=0.05,
        sun_intensity_multiplier=0.7,
    ),
}


@dataclass
class WeatherConfig:
    cloud_opacity: float
    rain_intensity: float
    snow_intensity: float
    wetness: float
    fog_density: float
    roughness_modifier: float
    displacement_height: float
    sky_brightness: float
    ambient_modifier: float


WEATHER_CONFIGS: Dict[WeatherType, WeatherConfig] = {
    WeatherType.CLEAR: WeatherConfig(
        cloud_opacity=0.0, rain_intensity=0.0, snow_intensity=0.0,
        wetness=0.0, fog_density=0.0, roughness_modifier=0.0,
        displacement_height=0.0, sky_brightness=1.0, ambient_modifier=0.0,
    ),
    WeatherType.CLOUDY: WeatherConfig(
        cloud_opacity=0.7, rain_intensity=0.0, snow_intensity=0.0,
        wetness=0.1, fog_density=0.05, roughness_modifier=0.0,
        displacement_height=0.0, sky_brightness=0.6, ambient_modifier=0.1,
    ),
    WeatherType.RAINY: WeatherConfig(
        cloud_opacity=0.9, rain_intensity=1.0, snow_intensity=0.0,
        wetness=0.8, fog_density=0.1, roughness_modifier=-0.3,
        displacement_height=0.0, sky_brightness=0.35, ambient_modifier=0.15,
    ),
    WeatherType.SNOWY: WeatherConfig(
        cloud_opacity=0.8, rain_intensity=0.0, snow_intensity=1.0,
        wetness=0.0, fog_density=0.15, roughness_modifier=0.1,
        displacement_height=0.15, sky_brightness=0.7, ambient_modifier=0.2,
    ),
}


@dataclass
class TimeKeyframe:
    hour: float
    season: Season
    weather: WeatherType
    label: str = ""


@dataclass
class TimeState:
    hour: float = 12.0
    year: int = 2026
    month: int = 6
    day: int = 21
    season: Season = Season.SUMMER
    weather: WeatherType = WeatherType.CLEAR
    latitude: float = 39.9042
    longitude: float = 116.4074
    timezone_offset: float = 8.0
    animation_speed: float = 1.0
    is_playing: bool = False
    keyframes: List[TimeKeyframe] = field(default_factory=list)


class TimeManager:
    def __init__(self, state: Optional[TimeState] = None):
        self.state = state or TimeState()
        self.solar_calc = SolarCalculator(
            self.state.latitude, self.state.longitude, self.state.timezone_offset
        )
        self._playback_time = 0.0

    def set_location(self, lat: float, lon: float, tz: float = 8.0):
        self.state.latitude = lat
        self.state.longitude = lon
        self.state.timezone_offset = tz
        self.solar_calc.set_location(lat, lon, tz)

    def set_date(self, year: int, month: int, day: int):
        self.state.year = year
        self.state.month = month
        self.state.day = day
        self.state.season = self._compute_season(month)

    def set_time(self, hour: float):
        self.state.hour = hour % 24

    def set_season(self, season: Season):
        self.state.season = season

    def set_weather(self, weather: WeatherType):
        self.state.weather = weather

    def get_sun_position(self) -> SunPosition:
        return self.solar_calc.compute_sun_position(
            self.state.year, self.state.month, self.state.day, self.state.hour
        )

    def get_day_trajectory(self, step_minutes: int = 10):
        return self.solar_calc.compute_day_trajectory(
            self.state.year, self.state.month, self.state.day, step_minutes
        )

    def get_season_config(self) -> SeasonConfig:
        return SEASON_CONFIGS[self.state.season]

    def get_weather_config(self) -> WeatherConfig:
        return WEATHER_CONFIGS[self.state.weather]

    def get_combined_lighting_params(self) -> Dict:
        sun_pos = self.get_sun_position()
        season_cfg = self.get_season_config()
        weather_cfg = self.get_weather_config()

        intensity = sun_pos.intensity * season_cfg.sun_intensity_multiplier
        if not sun_pos.is_daytime:
            intensity = 0.01

        color = sun_pos.color * season_cfg.sky_tint * weather_cfg.sky_brightness
        color = np.clip(color, 0, 1)

        ambient = 0.05 + season_cfg.ambient_offset + weather_cfg.ambient_modifier
        if not sun_pos.is_daytime:
            ambient = max(0.01, ambient * 0.3)

        roughness_mod = weather_cfg.roughness_modifier
        displacement = weather_cfg.displacement_height
        if self.state.season == Season.WINTER:
            displacement += 0.05

        return {
            "sun_direction": sun_pos.direction.tolist(),
            "sun_elevation": sun_pos.elevation,
            "sun_azimuth": sun_pos.azimuth,
            "sun_color": color.tolist(),
            "sun_intensity": float(intensity),
            "ambient": float(ambient),
            "is_daytime": sun_pos.is_daytime,
            "color_temperature": sun_pos.color_temperature,
            "season": self.state.season.value,
            "weather": self.state.weather.value,
            "leaf_color": season_cfg.leaf_color.tolist(),
            "leaf_density": season_cfg.leaf_density,
            "ground_color": season_cfg.ground_color.tolist(),
            "ground_density": season_cfg.ground_cover_density,
            "cloud_opacity": weather_cfg.cloud_opacity,
            "rain_intensity": weather_cfg.rain_intensity,
            "snow_intensity": weather_cfg.snow_intensity,
            "wetness": weather_cfg.wetness,
            "fog_density": weather_cfg.fog_density,
            "roughness_modifier": roughness_mod,
            "displacement_height": displacement,
            "sunrise_time": sun_pos.sunrise_time,
            "sunset_time": sun_pos.sunset_time,
            "hour": self.state.hour,
        }

    def get_nerf_condition_encoding(self) -> np.ndarray:
        season_cfg = self.get_season_config()
        weather_cfg = self.get_weather_config()

        hour_sin = math.sin(self.state.hour / 24.0 * 2 * math.pi)
        hour_cos = math.cos(self.state.hour / 24.0 * 2 * math.pi)

        season_map = {Season.SPRING: 0, Season.SUMMER: 1, Season.AUTUMN: 2, Season.WINTER: 3}
        season_onehot = np.zeros(4, dtype=np.float32)
        season_onehot[season_map[self.state.season]] = 1.0

        weather_map = {WeatherType.CLEAR: 0, WeatherType.CLOUDY: 1, WeatherType.RAINY: 2, WeatherType.SNOWY: 3}
        weather_onehot = np.zeros(4, dtype=np.float32)
        weather_onehot[weather_map[self.state.weather]] = 1.0

        enc = np.concatenate([
            [hour_sin, hour_cos],
            season_onehot,
            weather_onehot,
            [season_cfg.leaf_density],
            [weather_cfg.wetness],
            [weather_cfg.fog_density],
            [weather_cfg.cloud_opacity],
        ])
        return enc

    def add_keyframe(self, hour: float, season: Optional[Season] = None,
                      weather: Optional[WeatherType] = None, label: str = ""):
        kf = TimeKeyframe(
            hour=hour,
            season=season or self.state.season,
            weather=weather or self.state.weather,
            label=label or f"{int(hour):02d}:00",
        )
        self.state.keyframes.append(kf)
        self.state.keyframes.sort(key=lambda k: k.hour)

    def remove_keyframe(self, index: int):
        if 0 <= index < len(self.state.keyframes):
            self.state.keyframes.pop(index)

    def interpolate_keyframes(self, hour: float) -> TimeState:
        if not self.state.keyframes:
            return self.state

        sorted_kfs = sorted(self.state.keyframes, key=lambda k: k.hour)
        if hour <= sorted_kfs[0].hour:
            kf = sorted_kfs[0]
            self.state.hour = hour
            self.state.season = kf.season
            self.state.weather = kf.weather
            return self.state

        if hour >= sorted_kfs[-1].hour:
            kf = sorted_kfs[-1]
            self.state.hour = hour
            self.state.season = kf.season
            self.state.weather = kf.weather
            return self.state

        for i in range(len(sorted_kfs) - 1):
            if sorted_kfs[i].hour <= hour <= sorted_kfs[i + 1].hour:
                t = (hour - sorted_kfs[i].hour) / (sorted_kfs[i + 1].hour - sorted_kfs[i].hour)
                kf0, kf1 = sorted_kfs[i], sorted_kfs[i + 1]
                self.state.hour = hour
                if kf0.season == kf1.season:
                    self.state.season = kf0.season
                else:
                    self.state.season = kf0.season if t < 0.5 else kf1.season
                if kf0.weather == kf1.weather:
                    self.state.weather = kf0.weather
                else:
                    self.state.weather = kf0.weather if t < 0.5 else kf1.weather
                return self.state

        self.state.hour = hour
        return self.state

    def step_animation(self, dt: float):
        if not self.state.is_playing:
            return
        speed = self.state.animation_speed
        self._playback_time += dt * speed
        hour_step = dt * speed / 60.0
        self.state.hour = (self.state.hour + hour_step) % 24.0
        if self.state.keyframes:
            self.interpolate_keyframes(self.state.hour)

    @staticmethod
    def _compute_season(month: int) -> Season:
        if month in (3, 4, 5):
            return Season.SPRING
        elif month in (6, 7, 8):
            return Season.SUMMER
        elif month in (9, 10, 11):
            return Season.AUTUMN
        else:
            return Season.WINTER
