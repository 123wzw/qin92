import { useEffect, useMemo, useState } from 'react';
import { LineChart, Line, XAxis, YAxis, Tooltip, CartesianGrid, ResponsiveContainer, Area } from 'recharts';
import { useStore, apiFetch } from '../store';
import type { TrainingMetrics } from '../types';

const MAX_STEPS = 30000;

function getProgressColor(pct: number): string {
  if (pct < 0.33) return 'rgb(239 68 68)';
  if (pct < 0.66) return 'rgb(234 179 8)';
  return 'rgb(34 197 94)';
}

function formatAABB(aabb: number[][] | undefined): string {
  if (!aabb || aabb.length < 2) return '—';
  const [min, max] = aabb;
  const size = [0, 1, 2].map(i => (max[i] - min[i]).toFixed(2)).join(' × ');
  return size;
}

export default function TrainingPanel() {
  const dispatch = useStore(s => s.dispatch);
  const metrics = useStore(s => s.metrics);
  const cameras = useStore(s => s.cameras);
  const sfmStatus = useStore(s => s.sfmStatus);
  const [localMetrics, setLocalMetrics] = useState<TrainingMetrics>(metrics);

  useEffect(() => {
    setLocalMetrics(metrics);
  }, [metrics]);

  useEffect(() => {
    let cancelled = false;
    async function poll() {
      try {
        const m = await apiFetch<TrainingMetrics>('/api/training/metrics');
        if (!cancelled) {
          setLocalMetrics(m);
          dispatch({ type: 'SET_METRICS', metrics: m });
        }
      } catch {}
    }
    const id = setInterval(poll, 2000);
    poll();
    return () => { cancelled = true; clearInterval(id); };
  }, [dispatch]);

  const numImages = sfmStatus?.num_images ?? cameras.length ?? 0;
  const numCameras = cameras.length;
  const aabbSize = formatAABB(sfmStatus?.aabb);
  const step = localMetrics.step ?? 0;
  const pct = Math.min(1, Math.max(0, step / MAX_STEPS));
  const barColor = getProgressColor(pct);

  const chartData = useMemo(() => {
    const hist = localMetrics.history ?? [];
    if (hist.length === 0 && step > 0) {
      return [{ step, loss: localMetrics.loss, psnr: localMetrics.psnr }];
    }
    return hist;
  }, [localMetrics, step]);

  async function handleStart() {
    try {
      await apiFetch('/api/training/start', { method: 'POST' });
    } catch {}
  }

  async function handleStop() {
    try {
      await apiFetch('/api/training/stop', { method: 'POST' });
    } catch {}
  }

  const gridItems: { label: string; value: string | number }[] = [
    { label: 'Step', value: step.toLocaleString() },
    { label: 'Loss', value: localMetrics.loss ? localMetrics.loss.toFixed(5) : '—' },
    { label: 'PSNR', value: localMetrics.psnr ? `${localMetrics.psnr.toFixed(2)} dB` : '—' },
    { label: 'LR', value: localMetrics.lr ? localMetrics.lr.toExponential(2) : '—' },
    { label: 'Iter/s', value: localMetrics.it_per_sec ? localMetrics.it_per_sec.toFixed(2) : '—' },
    { label: '状态', value: localMetrics.training ? '训练中' : '空闲' },
  ];

  return (
    <div className="flex flex-col min-h-0">
      <div className="panel-title">训练</div>
      <div className="panel-body flex flex-col gap-4 overflow-y-auto">
        <div className="grid grid-cols-3 gap-2">
          <div className="bg-surface rounded p-2 text-center">
            <div className="text-xs text-subtext">已上传图片</div>
            <div className="text-lg font-semibold text-accent">{numImages}</div>
          </div>
          <div className="bg-surface rounded p-2 text-center">
            <div className="text-xs text-subtext">相机数</div>
            <div className="text-lg font-semibold text-accent">{numCameras}</div>
          </div>
          <div className="bg-surface rounded p-2 text-center">
            <div className="text-xs text-subtext">AABB 尺寸</div>
            <div className="text-xs font-semibold text-accent mt-1 truncate" title={aabbSize}>{aabbSize}</div>
          </div>
        </div>

        <div className="flex flex-col gap-2">
          <div className="flex gap-2">
            <button
              className={`btn btn-primary flex-1 ${localMetrics.training ? 'opacity-50 cursor-not-allowed' : ''}`}
              onClick={handleStart}
              disabled={localMetrics.training}
            >
              ▶ 开始训练
            </button>
            <button
              className={`btn btn-danger flex-1 ${!localMetrics.training ? 'opacity-50 cursor-not-allowed' : ''}`}
              onClick={handleStop}
              disabled={!localMetrics.training}
            >
              ■ 停止
            </button>
          </div>
          <div className="relative h-3 bg-surface rounded overflow-hidden border border-border">
            <div
              className="absolute inset-y-0 left-0 transition-all duration-500"
              style={{ width: `${pct * 100}%`, backgroundColor: barColor }}
            />
            <div className="absolute inset-0 flex items-center justify-center text-[10px] font-medium">
              {step.toLocaleString()} / {MAX_STEPS.toLocaleString()} ({(pct * 100).toFixed(1)}%)
            </div>
          </div>
        </div>

        <div className="grid grid-cols-2 grid-rows-3 gap-2">
          {gridItems.map(item => (
            <div key={item.label} className="bg-surface rounded p-2 flex flex-col items-start border border-border">
              <div className="text-[10px] text-subtext uppercase tracking-wider">{item.label}</div>
              <div className="text-sm font-mono font-semibold mt-0.5">{item.value}</div>
            </div>
          ))}
        </div>

        <div className="bg-surface rounded p-2 border border-border">
          <div className="text-xs text-subtext mb-1">PSNR / Loss 曲线</div>
          <div className="h-40 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={chartData} margin={{ top: 5, right: 10, left: 0, bottom: 5 }}>
                <defs>
                  <linearGradient id="psnrGradient" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="rgb(79 195 247)" stopOpacity={0.5} />
                    <stop offset="100%" stopColor="rgb(79 195 247)" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="rgb(48 56 70)" />
                <XAxis
                  dataKey="step"
                  tick={{ fontSize: 10, fill: 'rgb(140 150 170)' }}
                  stroke="rgb(48 56 70)"
                />
                <YAxis
                  yAxisId="psnr"
                  tick={{ fontSize: 10, fill: 'rgb(140 150 170)' }}
                  stroke="rgb(48 56 70)"
                  domain={['auto', 'auto']}
                />
                <YAxis
                  yAxisId="loss"
                  orientation="right"
                  tick={{ fontSize: 10, fill: 'rgb(140 150 170)' }}
                  stroke="rgb(48 56 70)"
                  domain={['auto', 'auto']}
                />
                <Tooltip
                  contentStyle={{
                    background: 'rgb(30 37 48)',
                    border: '1px solid rgb(48 56 70)',
                    borderRadius: 4,
                    fontSize: 11,
                  }}
                  labelStyle={{ color: 'rgb(227 232 240)' }}
                  itemStyle={{ color: 'rgb(227 232 240)' }}
                />
                <Area
                  yAxisId="psnr"
                  type="monotone"
                  dataKey="psnr"
                  stroke="rgb(79 195 247)"
                  strokeWidth={2}
                  fill="url(#psnrGradient)"
                  name="PSNR (dB)"
                  dot={false}
                  activeDot={{ r: 3 }}
                />
                <Line
                  yAxisId="loss"
                  type="monotone"
                  dataKey="loss"
                  stroke="rgb(156 39 176)"
                  strokeWidth={2}
                  dot={false}
                  name="Loss"
                  activeDot={{ r: 3 }}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <div className="flex justify-center gap-4 mt-1 text-[10px]">
            <span className="flex items-center gap-1">
              <span className="inline-block w-3 h-0.5 bg-accent" /> PSNR
            </span>
            <span className="flex items-center gap-1">
              <span className="inline-block w-3 h-0.5 bg-accent2" /> Loss
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}
