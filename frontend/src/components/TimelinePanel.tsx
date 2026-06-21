import { useState, useEffect, useRef } from 'react';
import { useStore, apiFetch } from '../store';

type OperationType = 'add' | 'delete' | 'move' | 'rotate' | 'scale' | 'material' | 'light';

interface HistoryNode {
  id: number;
  type: OperationType;
  label: string;
  time: number;
}

interface Keyframe {
  id: number;
  objectId: number;
  objectName: string;
  frame: number;
  property: 'translate' | 'rotate' | 'scale';
  value: number[];
}

const mockHistoryNodes: HistoryNode[] = [
  { id: 1, type: 'add', label: '添加物体 椅子', time: 0 },
  { id: 2, type: 'move', label: '移动 椅子', time: 1 },
  { id: 3, type: 'rotate', label: '旋转 桌子', time: 2 },
  { id: 4, type: 'scale', label: '缩放 台灯', time: 3 },
  { id: 5, type: 'material', label: '修改材质 沙发', time: 4 },
  { id: 6, type: 'light', label: '添加点光源', time: 5 },
  { id: 7, type: 'move', label: '移动 柜子', time: 6 },
  { id: 8, type: 'delete', label: '删除 装饰画', time: 7 },
  { id: 9, type: 'light', label: '修改方向光', time: 8 },
];

const OPERATION_COLORS: Record<OperationType, string> = {
  add: 'rgb(34 197 94)',
  delete: 'rgb(239 68 68)',
  move: 'rgb(79 195 247)',
  rotate: 'rgb(156 39 176)',
  scale: 'rgb(251 146 60)',
  material: 'rgb(250 204 21)',
  light: 'rgb(244 114 182)',
};

const OPERATION_ICONS: Record<OperationType, JSX.Element> = {
  add: (
    <svg className="w-3 h-3" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3">
      <path d="M12 5v14M5 12h14" />
    </svg>
  ),
  delete: (
    <svg className="w-3 h-3" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <path d="M3 6h18M8 6V4a2 2 0 012-2h4a2 2 0 012 2v2m3 0v14a2 2 0 01-2 2H7a2 2 0 01-2-2V6" />
    </svg>
  ),
  move: (
    <svg className="w-3 h-3" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <path d="M5 9l-3 3 3 3M9 5l3-3 3 3M15 19l-3 3-3-3M19 9l3 3-3 3M2 12h20M12 2v20" />
    </svg>
  ),
  rotate: (
    <svg className="w-3 h-3" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <path d="M23 4v6h-6M1 20v-6h6M20.49 9A9 9 0 005.64 5.64L1 10m22 4l-4.64 4.36A9 9 0 013.51 15" />
    </svg>
  ),
  scale: (
    <svg className="w-3 h-3" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <path d="M21 21l-6-6M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7" />
    </svg>
  ),
  material: (
    <svg className="w-3 h-3" viewBox="0 0 24 24" fill="currentColor">
      <circle cx="12" cy="12" r="9" />
    </svg>
  ),
  light: (
    <svg className="w-3 h-3" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <path d="M9 18h6M10 22h4M12 2a7 7 0 00-4 12.74V17a1 1 0 001 1h6a1 1 0 001-1v-2.26A7 7 0 0012 2z" />
    </svg>
  ),
};

export default function TimelinePanel() {
  const dispatch = useStore(s => s.dispatch);
  const undoStackSize = useStore(s => s.undoStackSize);
  const redoStackSize = useStore(s => s.redoStackSize);
  const objects = useStore(s => s.objects);

  const [activeTab, setActiveTab] = useState<'history' | 'keyframes'>('history');
  const [currentNodeId, setCurrentNodeId] = useState<number | null>(null);
  const [timelineScroll, setTimelineScroll] = useState(0);

  const [fps, setFps] = useState(30);
  const [currentFrame, setCurrentFrame] = useState(0);
  const [totalFrames, setTotalFrames] = useState(240);
  const [isPlaying, setIsPlaying] = useState(false);
  const [keyframes, setKeyframes] = useState<Keyframe[]>([]);
  const [selectedObjectId, setSelectedObjectId] = useState<number | null>(null);
  const [selectedProperty, setSelectedProperty] = useState<'translate' | 'rotate' | 'scale'>('translate');

  const playIntervalRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const timelineRef = useRef<HTMLDivElement>(null);

  const historyNodes = mockHistoryNodes;
  const maxTime = historyNodes.length > 0 ? historyNodes[historyNodes.length - 1].time + 1 : 10;

  useEffect(() => {
    if (isPlaying) {
      playIntervalRef.current = setInterval(() => {
        setCurrentFrame(f => {
          if (f >= totalFrames - 1) {
            setIsPlaying(false);
            return 0;
          }
          return f + 1;
        });
      }, 1000 / fps);
    }
    return () => {
      if (playIntervalRef.current) clearInterval(playIntervalRef.current);
    };
  }, [isPlaying, fps, totalFrames]);

  async function handleUndo(times: number = 1) {
    for (let i = 0; i < times; i++) {
      await apiFetch('/api/history/undo', { method: 'POST' });
    }
    const sizes = await apiFetch('/api/history/sizes');
    dispatch({ type: 'SET_HISTORY_SIZES', undo: sizes.undo, redo: sizes.redo });
  }

  async function handleRedo(times: number = 1) {
    for (let i = 0; i < times; i++) {
      await apiFetch('/api/history/redo', { method: 'POST' });
    }
    const sizes = await apiFetch('/api/history/sizes');
    dispatch({ type: 'SET_HISTORY_SIZES', undo: sizes.undo, redo: sizes.redo });
  }

  function jumpToNode(nodeId: number) {
    const idx = historyNodes.findIndex(n => n.id === nodeId);
    if (idx < 0) return;
    const currentIdx = currentNodeId
      ? historyNodes.findIndex(n => n.id === currentNodeId)
      : undoStackSize;
    const steps = currentIdx - idx;
    setCurrentNodeId(nodeId);
    if (steps > 0) handleUndo(steps);
    else if (steps < 0) handleRedo(-steps);
  }

  function addKeyframe() {
    if (!selectedObjectId) return;
    const obj = objects.find(o => o.id === selectedObjectId);
    if (!obj) return;
    let value: number[] = [0, 0, 0];
    if (selectedProperty === 'translate' && obj.transform) {
      value = [obj.transform[0][3], obj.transform[1][3], obj.transform[2][3]];
    }
    const kf: Keyframe = {
      id: Date.now(),
      objectId: obj.id,
      objectName: obj.name,
      frame: currentFrame,
      property: selectedProperty,
      value,
    };
    setKeyframes(k => [...k, kf]);
  }

  function removeKeyframe(id: number) {
    setKeyframes(k => k.filter(kf => kf.id !== id));
  }

  async function exportSequence() {
    try {
      await apiFetch('/api/animation/export', {
        method: 'POST',
        body: JSON.stringify({ fps, totalFrames, keyframes }),
      });
    } catch (err) {
      console.error('Export failed:', err);
    }
  }

  const frameToPx = (f: number) => (f / totalFrames) * 100;
  const timeToPx = (t: number) => (t / maxTime) * 100;

  return (
    <div className="flex flex-col border-t border-border bg-panel h-56">
      <div className="flex items-center border-b border-border">
        <div className="flex">
          <button
            className={`px-4 py-1.5 text-xs font-medium transition-colors ${
              activeTab === 'history'
                ? 'text-accent border-b-2 border-accent bg-surface/50'
                : 'text-subtext hover:text-text'
            }`}
            onClick={() => setActiveTab('history')}
          >
            操作历史
          </button>
          <button
            className={`px-4 py-1.5 text-xs font-medium transition-colors ${
              activeTab === 'keyframes'
                ? 'text-accent border-b-2 border-accent bg-surface/50'
                : 'text-subtext hover:text-text'
            }`}
            onClick={() => setActiveTab('keyframes')}
          >
            关键帧
          </button>
        </div>
        <div className="flex-1" />
      </div>

      {activeTab === 'history' ? (
        <div className="flex-1 flex flex-col min-h-0">
          <div
            ref={timelineRef}
            className="flex-1 relative overflow-x-auto overflow-y-hidden bg-surface/30"
            onScroll={(e) => setTimelineScroll(e.currentTarget.scrollLeft)}
          >
            <div className="relative h-full" style={{ width: `${Math.max(100, maxTime * 80)}px`, minWidth: '100%' }}>
              <div className="absolute top-0 left-0 right-0 h-5 border-b border-border flex items-end px-2">
                {Array.from({ length: Math.ceil(maxTime) + 1 }).map((_, i) => (
                  <div
                    key={i}
                    className="absolute text-[10px] text-subtext"
                    style={{ left: `${timeToPx(i)}%`, transform: 'translateX(-50%)' }}
                  >
                    <div className="w-px h-2 bg-border mx-auto mb-0.5" />
                    {i}
                  </div>
                ))}
              </div>

              <div className="absolute left-0 right-0 top-8 bottom-8 flex items-center">
                <div className="h-px w-full bg-border" />
              </div>

              {historyNodes.map(node => (
                <button
                  key={node.id}
                  className="absolute top-1/2 -translate-y-1/2 group"
                  style={{ left: `calc(${timeToPx(node.time)}% + 4px)` }}
                  onClick={() => jumpToNode(node.id)}
                  title={`${node.label}`}
                >
                  <div
                    className={`w-5 h-5 rounded-full flex items-center justify-center transition-all border-2 ${
                      currentNodeId === node.id
                        ? 'scale-125 border-white shadow-lg'
                        : 'border-panel hover:scale-110'
                    }`}
                    style={{ backgroundColor: OPERATION_COLORS[node.type], color: 'white' }}
                  >
                    {OPERATION_ICONS[node.type]}
                  </div>
                  <div className="absolute top-full mt-1 left-1/2 -translate-x-1/2 opacity-0 group-hover:opacity-100 transition-opacity pointer-events-none z-10">
                    <div className="bg-panel border border-border rounded px-2 py-1 text-[10px] whitespace-nowrap shadow-lg">
                      <div className="font-medium">{node.label}</div>
                      <div className="text-subtext">T={node.time}</div>
                    </div>
                  </div>
                </button>
              ))}
            </div>
          </div>

          <div className="flex items-center gap-2 px-3 py-2 border-t border-border bg-panel">
            <button
              className="btn btn-ghost flex items-center gap-1 disabled:opacity-50"
              onClick={() => handleUndo()}
              disabled={undoStackSize === 0}
            >
              <svg className="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M3 10h10a5 5 0 015 5v2M3 10l4-4M3 10l4 4" />
              </svg>
              <span className="text-xs">Undo</span>
            </button>
            <div className="text-xs text-subtext tabular-nums min-w-12 text-center">
              {undoStackSize} / {redoStackSize}
            </div>
            <button
              className="btn btn-ghost flex items-center gap-1 disabled:opacity-50"
              onClick={() => handleRedo()}
              disabled={redoStackSize === 0}
            >
              <svg className="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M21 10H11a5 5 0 00-5 5v2M21 10l-4-4M21 10l-4 4" />
              </svg>
              <span className="text-xs">Redo</span>
            </button>
            <div className="flex-1" />
            <div className="flex flex-wrap gap-1 items-center">
              {(Object.keys(OPERATION_COLORS) as OperationType[]).map(type => (
                <div key={type} className="flex items-center gap-1 text-[10px] text-subtext">
                  <div
                    className="w-2.5 h-2.5 rounded-full"
                    style={{ backgroundColor: OPERATION_COLORS[type] }}
                  />
                  {({ add: '添加', delete: '删除', move: '移动', rotate: '旋转', scale: '缩放', material: '材质', light: '光照' } as Record<OperationType, string>)[type]}
                </div>
              ))}
            </div>
          </div>
        </div>
      ) : (
        <div className="flex-1 flex flex-col min-h-0">
          <div className="flex items-center gap-2 px-3 py-1.5 border-b border-border bg-surface/30 text-xs">
            <select
              value={selectedObjectId ?? ''}
              onChange={(e) => setSelectedObjectId(e.target.value ? parseInt(e.target.value) : null)}
              className="w-32"
            >
              <option value="">选择物体...</option>
              {objects.map(o => (
                <option key={o.id} value={o.id}>{o.name}</option>
              ))}
            </select>
            <select
              value={selectedProperty}
              onChange={(e) => setSelectedProperty(e.target.value as any)}
              className="w-24"
            >
              <option value="translate">位移</option>
              <option value="rotate">旋转</option>
              <option value="scale">缩放</option>
            </select>
            <button className="btn btn-primary text-xs" onClick={addKeyframe} disabled={!selectedObjectId}>
              + 插入关键帧
            </button>
            <div className="flex-1" />
            <label className="flex items-center gap-1">
              <span className="text-subtext">FPS</span>
              <select
                value={fps}
                onChange={(e) => setFps(parseInt(e.target.value))}
                className="w-16"
              >
                <option value={24}>24</option>
                <option value={30}>30</option>
                <option value={60}>60</option>
              </select>
            </label>
            <label className="flex items-center gap-1">
              <span className="text-subtext">帧</span>
              <input
                type="number"
                value={currentFrame}
                onChange={(e) => setCurrentFrame(Math.max(0, Math.min(totalFrames - 1, parseInt(e.target.value) || 0)))}
                className="w-16"
                min={0}
                max={totalFrames - 1}
              />
              <span className="text-subtext">/ {totalFrames}</span>
            </label>
            <button
              className="btn btn-ghost flex items-center gap-1"
              onClick={() => setIsPlaying(p => !p)}
            >
              {isPlaying ? (
                <>
                  <svg className="w-3.5 h-3.5" viewBox="0 0 24 24" fill="currentColor">
                    <rect x="6" y="5" width="4" height="14" />
                    <rect x="14" y="5" width="4" height="14" />
                  </svg>
                  暂停
                </>
              ) : (
                <>
                  <svg className="w-3.5 h-3.5" viewBox="0 0 24 24" fill="currentColor">
                    <path d="M8 5v14l11-7z" />
                  </svg>
                  播放
                </>
              )}
            </button>
          </div>

          <div className="flex-1 relative overflow-auto bg-surface/30">
            <div className="relative" style={{ minHeight: '100%', minWidth: '100%' }}>
              <div className="sticky top-0 z-20 bg-surface border-b border-border h-6 flex items-end px-2">
                {Array.from({ length: Math.ceil(totalFrames / fps) + 1 }).map((_, i) => (
                  <div
                    key={i}
                    className="absolute text-[10px] text-subtext"
                    style={{ left: `${frameToPx(i * fps)}%`, transform: 'translateX(-50%)' }}
                  >
                    <div className="w-px h-2 bg-border mx-auto mb-0.5" />
                    {i}s
                  </div>
                ))}
              </div>

              <div
                className="absolute top-0 bottom-0 w-px bg-accent z-10 pointer-events-none"
                style={{ left: `${frameToPx(currentFrame)}%` }}
              >
                <div className="absolute -top-0.5 left-1/2 -translate-x-1/2 w-0 h-0 border-l-[6px] border-r-[6px] border-t-[8px] border-l-transparent border-r-transparent border-t-accent" />
              </div>

              {objects.length === 0 ? (
                <div className="text-xs text-subtext p-4 text-center">场景中无物体</div>
              ) : (
                objects.map(obj => {
                  const objKfs = keyframes.filter(k => k.objectId === obj.id);
                  return (
                    <div key={obj.id} className="flex border-b border-border/50 h-10">
                      <div className="w-32 shrink-0 border-r border-border/50 px-2 py-2 text-xs truncate flex items-center gap-1.5 bg-panel/50">
                        <div className="w-3 h-3 rounded bg-accent2/40" />
                        {obj.name}
                      </div>
                      <div className="flex-1 relative">
                        {['translate', 'rotate', 'scale'].map((prop, row) => (
                          <div
                            key={prop}
                            className="absolute left-0 right-0 h-[10px]"
                            style={{ top: `${row * 10 + 2}px` }}
                          >
                            <div className="absolute inset-0 border-b border-border/30" />
                            {objKfs
                              .filter(k => k.property === prop)
                              .map(kf => (
                                <button
                                  key={kf.id}
                                  className="absolute top-1/2 -translate-y-1/2 w-3 h-3 rotate-45 bg-accent border border-white hover:scale-125 transition-transform z-10"
                                  style={{ left: `calc(${frameToPx(kf.frame)}% - 6px)` }}
                                  onClick={() => {
                                    if (confirm('删除此关键帧?')) removeKeyframe(kf.id);
                                  }}
                                  title={`帧 ${kf.frame}: ${prop} = [${kf.value.map(v => v.toFixed(2)).join(', ')}]`}
                                />
                              ))}
                          </div>
                        ))}
                      </div>
                    </div>
                  );
                })
              )}
            </div>
          </div>

          <div className="flex items-center gap-2 px-3 py-2 border-t border-border bg-panel">
            <div className="flex-1" />
            <button className="btn btn-primary flex items-center gap-1" onClick={exportSequence}>
              <svg className="w-3.5 h-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4M7 10l5 5 5-5M12 15V3" />
              </svg>
              导出序列
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
