import { useState } from 'react';
import { useStore, apiFetch } from '@/store';
import {
  SelectOutlined,
  SwapOutlined,
  ColumnWidthOutlined,
  ZoomInOutlined,
  UndoOutlined,
  RedoOutlined,
  FullscreenOutlined,
  FullscreenExitOutlined,
} from '@ant-design/icons';

function ToolButton({
  active,
  onClick,
  children,
  title,
}: {
  active: boolean;
  onClick: () => void;
  children: React.ReactNode;
  title: string;
}) {
  return (
    <button
      onClick={onClick}
      title={title}
      className={`w-9 h-9 flex items-center justify-center rounded text-sm transition-colors ${
        active
          ? 'bg-accent text-black'
          : 'hover:bg-border text-text'
      }`}
    >
      {children}
    </button>
  );
}

function Divider() {
  return <div className="w-px h-6 bg-border mx-1" />;
}

export default function Toolbar() {
  const dispatch = useStore(s => s.dispatch);
  const selectedTool = useStore(s => s.selectedTool);
  const undoStackSize = useStore(s => s.undoStackSize);
  const redoStackSize = useStore(s => s.redoStackSize);
  const metrics = useStore(s => s.metrics);
  const [resolution, setResolution] = useState('1080p');
  const [isFullscreen, setIsFullscreen] = useState(false);

  const tools: { key: any; icon: React.ReactNode; title: string }[] = [
    { key: 'select', icon: <SelectOutlined />, title: '选择 (V)' },
    { key: 'move', icon: <SwapOutlined />, title: '移动 (G)' },
    { key: 'rotate', icon: <ColumnWidthOutlined />, title: '旋转 (R)' },
    { key: 'scale', icon: <ZoomInOutlined />, title: '缩放 (S)' },
    { key: 'paint', icon: <span className="text-lg">🖌️</span>, title: '画笔 (B)' },
  ];

  async function handleUndo() {
    try {
      await apiFetch('/api/history/undo', { method: 'POST' });
      const objs = await apiFetch('/api/objects/list');
      dispatch({ type: 'SET_OBJECTS', objects: objs });
    } catch {}
  }

  async function handleRedo() {
    try {
      await apiFetch('/api/history/redo', { method: 'POST' });
      const objs = await apiFetch('/api/objects/list');
      dispatch({ type: 'SET_OBJECTS', objects: objs });
    } catch {}
  }

  async function handleResolutionChange(res: string) {
    setResolution(res);
    try {
      await apiFetch('/api/render/resolution', {
        method: 'POST',
        body: JSON.stringify({ resolution: res }),
      });
    } catch {}
  }

  function toggleFullscreen() {
    if (!document.fullscreenElement) {
      document.documentElement.requestFullscreen();
      setIsFullscreen(true);
    } else {
      document.exitFullscreen();
      setIsFullscreen(false);
    }
  }

  const fps = metrics.it_per_sec > 0 ? Math.round(metrics.it_per_sec) : 0;

  return (
    <div className="flex h-10 bg-surface border-b border-border items-center px-3 gap-1 shrink-0">
      <div className="flex items-center gap-0.5">
        {tools.map(t => (
          <ToolButton
            key={t.key}
            active={selectedTool === t.key}
            onClick={() => dispatch({ type: 'SET_TOOL', tool: t.key })}
            title={t.title}
          >
            {t.icon}
          </ToolButton>
        ))}
      </div>

      <Divider />

      <div className="flex items-center gap-0.5">
        <button
          onClick={handleUndo}
          disabled={undoStackSize <= 0}
          title="撤销 (Ctrl+Z)"
          className={`w-9 h-9 flex items-center justify-center rounded text-sm transition-colors ${
            undoStackSize <= 0
              ? 'text-gray-600 cursor-not-allowed'
              : 'hover:bg-border text-text'
          }`}
        >
          <UndoOutlined />
        </button>
        <button
          onClick={handleRedo}
          disabled={redoStackSize <= 0}
          title="重做 (Ctrl+Y)"
          className={`w-9 h-9 flex items-center justify-center rounded text-sm transition-colors ${
            redoStackSize <= 0
              ? 'text-gray-600 cursor-not-allowed'
              : 'hover:bg-border text-text'
          }`}
        >
          <RedoOutlined />
        </button>
      </div>

      <div className="flex-1" />

      <div className="flex items-center gap-2">
        <div className="flex items-center bg-panel rounded border border-border overflow-hidden">
          {(['720p', '1080p', '4K'] as const).map(res => (
            <button
              key={res}
              onClick={() => handleResolutionChange(res)}
              className={`px-2 py-1 text-xs transition-colors ${
                resolution === res
                  ? 'bg-accent text-black'
                  : 'hover:bg-border text-subtext'
              }`}
            >
              {res}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-1 px-2 py-1 rounded bg-panel border border-border text-xs text-subtext">
          <span className="w-2 h-2 rounded-full bg-green-500" />
          {fps} FPS
        </div>

        <button
          onClick={toggleFullscreen}
          title="全屏 (F11)"
          className="w-9 h-9 flex items-center justify-center rounded text-sm hover:bg-border text-text transition-colors"
        >
          {isFullscreen ? <FullscreenExitOutlined /> : <FullscreenOutlined />}
        </button>
      </div>
    </div>
  );
}
