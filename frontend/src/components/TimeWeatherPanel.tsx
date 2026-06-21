import { useState, useEffect, useRef, useCallback } from 'react';
import { apiFetch } from '../store';

const SEASONS = [
  { value: 'spring', label: '春', icon: '🌸', color: '#4caf50' },
  { value: 'summer', label: '夏', icon: '☀️', color: '#ff9800' },
  { value: 'autumn', label: '秋', icon: '🍂', color: '#e65100' },
  { value: 'winter', label: '冬', icon: '❄️', color: '#42a5f5' },
];

const WEATHERS = [
  { value: 'clear', label: '晴', icon: '☀️' },
  { value: 'cloudy', label: '云', icon: '☁️' },
  { value: 'rainy', label: '雨', icon: '🌧️' },
  { value: 'snowy', label: '雪', icon: '🌨️' },
];

interface TimeKeyframe {
  hour: number;
  season: string;
  weather: string;
  label: string;
}

interface SunTrajectoryPoint {
  hour: number;
  azimuth: number;
  elevation: number;
  color_temperature: number;
  intensity: number;
  color: number[];
}

function formatHour(h: number): string {
  const hh = Math.floor(h) % 24;
  const mm = Math.floor((h % 1) * 60);
  return `${hh.toString().padStart(2, '0')}:${mm.toString().padStart(2, '0')}`;
}

function ctToColor(ct: number): string {
  const t = ct / 100;
  let r: number, g: number, b: number;
  if (t <= 66) { r = 255; } else { r = Math.min(255, Math.max(0, 329.698727446 * Math.pow(t - 60, -0.1332047592))); }
  if (t <= 66) { g = Math.min(255, Math.max(0, 99.4708025861 * Math.log(t) - 161.1195681661)); } else { g = Math.min(255, Math.max(0, 288.1221695283 * Math.pow(t - 60, -0.0755148492))); }
  if (t >= 66) { b = 255; } else if (t <= 19) { b = 0; } else { b = Math.min(255, Math.max(0, 138.5177312231 * Math.log(t - 10) - 305.0447927307)); }
  return `rgb(${Math.round(r)},${Math.round(g)},${Math.round(b)})`;
}

export default function TimeWeatherPanel() {
  const [hour, setHour] = useState(12.0);
  const [season, setSeason] = useState('summer');
  const [weather, setWeather] = useState('clear');
  const [latitude, setLatitude] = useState(39.9042);
  const [longitude, setLongitude] = useState(116.4074);
  const [isPlaying, setIsPlaying] = useState(false);
  const [animSpeed, setAnimSpeed] = useState(1.0);
  const [trajectory, setTrajectory] = useState<SunTrajectoryPoint[]>([]);
  const [sunriseTime, setSunriseTime] = useState(6);
  const [sunsetTime, setSunsetTime] = useState(18);
  const [keyframes, setKeyframes] = useState<TimeKeyframe[]>([]);
  const [date, setDate] = useState('2026-06-21');
  const [isDaytime, setIsDaytime] = useState(true);

  const playRef = useRef<number | null>(null);
  const lastTickRef = useRef<number>(0);

  const fetchState = useCallback(async () => {
    try {
      const res = await apiFetch('/api/time/state');
      setHour(res.hour);
      setSeason(res.season);
      setWeather(res.weather);
      setIsDaytime(res.is_daytime);
    } catch {}
  }, []);

  const fetchTrajectory = useCallback(async () => {
    try {
      const res = await apiFetch('/api/time/trajectory');
      setTrajectory(res.points || []);
      setSunriseTime(res.sunrise || 6);
      setSunsetTime(res.sunset || 18);
    } catch {}
  }, []);

  const fetchKeyframes = useCallback(async () => {
    try {
      const res = await apiFetch('/api/time/keyframes');
      setKeyframes(res.keyframes || []);
    } catch {}
  }, []);

  useEffect(() => { fetchState(); fetchTrajectory(); fetchKeyframes(); }, [fetchState, fetchTrajectory, fetchKeyframes]);

  useEffect(() => {
    if (isPlaying) {
      lastTickRef.current = performance.now();
      const tick = () => {
        const now = performance.now();
        const dt = (now - lastTickRef.current) / 1000;
        lastTickRef.current = now;
        setHour(h => {
          const next = (h + dt * animSpeed / 60) % 24;
          return next;
        });
        playRef.current = requestAnimationFrame(tick);
      };
      playRef.current = requestAnimationFrame(tick);
      apiFetch('/api/time/animation', { method: 'POST', body: JSON.stringify({ is_playing: true, speed: animSpeed }) });
    } else {
      if (playRef.current) cancelAnimationFrame(playRef.current);
      apiFetch('/api/time/animation', { method: 'POST', body: JSON.stringify({ is_playing: false, speed: animSpeed }) });
    }
    return () => { if (playRef.current) cancelAnimationFrame(playRef.current); };
  }, [isPlaying, animSpeed]);

  useEffect(() => {
    const t = setTimeout(async () => {
      try {
        const parts = date.split('-');
        await apiFetch('/api/time/set', {
          method: 'POST',
          body: JSON.stringify({ hour, year: +parts[0], month: +parts[1], day: +parts[2] }),
        });
      } catch {}
    }, 100);
    return () => clearTimeout(t);
  }, [hour, date]);

  async function handleSeasonChange(s: string) {
    setSeason(s);
    try { await apiFetch('/api/time/season', { method: 'POST', body: JSON.stringify({ season: s }) }); } catch {}
  }

  async function handleWeatherChange(w: string) {
    setWeather(w);
    try { await apiFetch('/api/time/weather', { method: 'POST', body: JSON.stringify({ weather: w }) }); } catch {}
  }

  async function handleLocationSubmit() {
    try { await apiFetch('/api/time/location', { method: 'POST', body: JSON.stringify({ latitude, longitude, timezone_offset: 8 }) }); fetchTrajectory(); } catch {}
  }

  async function addKeyframe() {
    try {
      const res = await apiFetch('/api/time/keyframe', {
        method: 'POST',
        body: JSON.stringify({ hour, season, weather, label: formatHour(hour) }),
      });
      setKeyframes(res.keyframes || []);
    } catch {}
  }

  async function removeKeyframe(idx: number) {
    try {
      const res = await apiFetch(`/api/time/keyframe/${idx}`, { method: 'DELETE' });
      setKeyframes(res.keyframes || []);
    } catch {}
  }

  const hourToX = (h: number) => (h / 24) * 100;

  const sunPoint = trajectory.find(p => Math.abs(p.hour - hour) < 0.2);

  return (
    <div className="flex flex-col border-b border-border bg-panel">
      <div className="panel-title">时间 & 天气</div>
      <div className="panel-body flex flex-col gap-3 overflow-y-auto max-h-[420px]">

        <section className="space-y-2">
          <div className="text-xs font-medium text-subtext">时间控制</div>
          <div className="flex items-center gap-2">
            <input
              type="range"
              min="0" max="24" step="0.05"
              value={hour}
              onChange={e => setHour(parseFloat(e.target.value))}
              className="flex-1"
            />
            <span className="text-xs font-mono tabular-nums min-w-12 text-right text-accent">
              {formatHour(hour)}
            </span>
          </div>
          <div className="flex items-center gap-1.5">
            <button
              className={`btn btn-ghost text-xs px-2 py-1 ${isPlaying ? 'bg-accent/20 text-accent' : ''}`}
              onClick={() => setIsPlaying(!isPlaying)}
            >
              {isPlaying ? '⏸ 暂停' : '▶ 播放'}
            </button>
            <select
              value={animSpeed}
              onChange={e => setAnimSpeed(parseFloat(e.target.value))}
              className="text-xs w-20"
            >
              <option value={0.5}>0.5x</option>
              <option value={1}>1x</option>
              <option value={2}>2x</option>
              <option value={5}>5x</option>
              <option value={10}>10x</option>
            </select>
            <div className="flex-1" />
            <span className="text-[10px] text-subtext">
              {isDaytime ? '☀️ 白天' : '🌙 夜晚'}
            </span>
          </div>
        </section>

        <section className="space-y-1.5">
          <div className="text-xs font-medium text-subtext">太阳轨迹</div>
          <div className="relative h-16 bg-surface/50 rounded border border-border overflow-hidden">
            <svg viewBox="0 0 100 40" className="w-full h-full" preserveAspectRatio="none">
              <line x1="0" y1="38" x2="100" y2="38" stroke="var(--border)" strokeWidth="0.5" />
              {sunriseTime > 0 && (
                <line x1={hourToX(sunriseTime)} y1="0" x2={hourToX(sunriseTime)} y2="40" stroke="#ffcc80" strokeWidth="0.3" strokeDasharray="1,2" />
              )}
              {sunsetTime > 0 && (
                <line x1={hourToX(sunsetTime)} y1="0" x2={hourToX(sunsetTime)} y2="40" stroke="#ff8a65" strokeWidth="0.3" strokeDasharray="1,2" />
              )}
              {trajectory.length > 0 && (
                <polyline
                  fill="none"
                  stroke="#ffc107"
                  strokeWidth="0.8"
                  points={trajectory
                    .filter(p => p.elevation > -5)
                    .map(p => `${hourToX(p.hour)},${38 - Math.max(0, p.elevation) / 90 * 36}`)
                    .join(' ')}
                />
              )}
              {sunPoint && sunPoint.elevation > -5 && (
                <circle
                  cx={hourToX(sunPoint.hour)}
                  cy={38 - Math.max(0, sunPoint.elevation) / 90 * 36}
                  r="2.5"
                  fill={ctToColor(sunPoint.color_temperature)}
                  stroke="white"
                  strokeWidth="0.5"
                />
              )}
              <line x1={hourToX(hour)} y1="0" x2={hourToX(hour)} y2="40" stroke="var(--accent)" strokeWidth="0.4" />
            </svg>
            <div className="absolute bottom-0 left-0 right-0 flex justify-between px-1 text-[8px] text-subtext">
              <span>0:00</span>
              <span>6:00</span>
              <span>12:00</span>
              <span>18:00</span>
              <span>24:00</span>
            </div>
          </div>
        </section>

        <section className="space-y-1.5">
          <div className="text-xs font-medium text-subtext">日期</div>
          <input
            type="date"
            value={date}
            onChange={e => setDate(e.target.value)}
            className="w-full text-xs"
          />
        </section>

        <section className="space-y-1.5">
          <div className="text-xs font-medium text-subtext">地理位置</div>
          <div className="grid grid-cols-2 gap-1.5">
            <div>
              <label className="text-[10px] text-subtext">纬度</label>
              <input
                type="number" step="0.01"
                value={latitude}
                onChange={e => setLatitude(parseFloat(e.target.value) || 0)}
                className="w-full text-xs"
              />
            </div>
            <div>
              <label className="text-[10px] text-subtext">经度</label>
              <input
                type="number" step="0.01"
                value={longitude}
                onChange={e => setLongitude(parseFloat(e.target.value) || 0)}
                className="w-full text-xs"
              />
            </div>
          </div>
          <button className="btn btn-ghost text-xs w-full" onClick={handleLocationSubmit}>
            应用位置
          </button>
        </section>

        <section className="space-y-1.5">
          <div className="text-xs font-medium text-subtext">季节</div>
          <div className="grid grid-cols-4 gap-1">
            {SEASONS.map(s => (
              <button
                key={s.value}
                className={`flex flex-col items-center py-1.5 rounded border transition-all ${
                  season === s.value
                    ? 'border-accent bg-accent/15 text-accent'
                    : 'border-border hover:border-accent/50'
                }`}
                onClick={() => handleSeasonChange(s.value)}
              >
                <span className="text-sm">{s.icon}</span>
                <span className="text-[10px] mt-0.5">{s.label}</span>
              </button>
            ))}
          </div>
        </section>

        <section className="space-y-1.5">
          <div className="text-xs font-medium text-subtext">天气</div>
          <div className="grid grid-cols-4 gap-1">
            {WEATHERS.map(w => (
              <button
                key={w.value}
                className={`flex flex-col items-center py-1.5 rounded border transition-all ${
                  weather === w.value
                    ? 'border-accent bg-accent/15 text-accent'
                    : 'border-border hover:border-accent/50'
                }`}
                onClick={() => handleWeatherChange(w.value)}
              >
                <span className="text-sm">{w.icon}</span>
                <span className="text-[10px] mt-0.5">{w.label}</span>
              </button>
            ))}
          </div>
        </section>

        <section className="space-y-1.5">
          <div className="flex items-center justify-between">
            <div className="text-xs font-medium text-subtext">时间关键帧</div>
            <button className="btn btn-ghost text-[10px] px-1.5 py-0.5" onClick={addKeyframe}>
              + 添加
            </button>
          </div>
          {keyframes.length > 0 ? (
            <div className="flex flex-col gap-0.5 max-h-24 overflow-y-auto">
              {keyframes.map((kf, idx) => (
                <div key={idx} className="flex items-center gap-1.5 px-2 py-1 bg-surface/50 rounded text-xs">
                  <span className="font-mono text-accent">{formatHour(kf.hour)}</span>
                  <span className="text-subtext">{SEASONS.find(s => s.value === kf.season)?.icon}</span>
                  <span className="text-subtext">{WEATHERS.find(w => w.value === kf.weather)?.icon}</span>
                  <span className="flex-1 truncate text-subtext">{kf.label}</span>
                  <button
                    className="text-red-400 hover:text-red-300 text-[10px]"
                    onClick={() => removeKeyframe(idx)}
                  >
                    ✕
                  </button>
                </div>
              ))}
            </div>
          ) : (
            <div className="text-[10px] text-subtext text-center py-2">
              拖动时间轴到目标时刻，点击"添加"
            </div>
          )}

          {keyframes.length > 1 && (
            <div className="relative h-8 bg-surface/50 rounded border border-border">
              <svg viewBox="0 0 100 20" className="w-full h-full" preserveAspectRatio="none">
                <line x1="0" y1="10" x2="100" y2="10" stroke="var(--border)" strokeWidth="0.5" />
                {keyframes.map((kf, idx) => (
                  <g key={idx}>
                    <circle
                      cx={hourToX(kf.hour)} cy="10" r="3"
                      fill={SEASONS.find(s => s.value === kf.season)?.color || 'var(--accent)'}
                      stroke="white" strokeWidth="0.8"
                    />
                    <text x={hourToX(kf.hour)} y="18" textAnchor="middle" fill="var(--subtext)" fontSize="4">
                      {formatHour(kf.hour)}
                    </text>
                  </g>
                ))}
                <line x1={hourToX(hour)} y1="0" x2={hourToX(hour)} y2="20" stroke="var(--accent)" strokeWidth="0.5" />
              </svg>
            </div>
          )}
        </section>

        {weather === 'rainy' && (
          <section className="space-y-1 px-2 py-1.5 bg-blue-500/10 rounded border border-blue-500/20">
            <div className="text-[10px] text-blue-300">🌧️ 雨天效果已启用</div>
            <div className="text-[10px] text-subtext">• 地面粗糙度降低（湿润反射）</div>
            <div className="text-[10px] text-subtext">• 雨滴粒子渲染中</div>
            <div className="text-[10px] text-subtext">• 雾效增强，能见度降低</div>
          </section>
        )}

        {weather === 'snowy' && (
          <section className="space-y-1 px-2 py-1.5 bg-cyan-500/10 rounded border border-cyan-500/20">
            <div className="text-[10px] text-cyan-300">🌨️ 雪天效果已启用</div>
            <div className="text-[10px] text-subtext">• 地面积雪（位移贴图增加高度）</div>
            <div className="text-[10px] text-subtext">• 飘雪粒子渲染中</div>
            <div className="text-[10px] text-subtext">• 雪天 NeRF 密度场调整</div>
          </section>
        )}

        {season === 'winter' && (
          <section className="space-y-1 px-2 py-1.5 bg-blue-400/10 rounded border border-blue-400/20">
            <div className="text-[10px] text-blue-200">❄️ 冬季模式</div>
            <div className="text-[10px] text-subtext">• 树叶密度降低至 5%，光线穿透树枝</div>
            <div className="text-[10px] text-subtext">• 地面颜色偏白（积雪）</div>
            <div className="text-[10px] text-subtext">• 环境光增强，太阳强度降低</div>
          </section>
        )}

      </div>
    </div>
  );
}
