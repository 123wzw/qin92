import { useEffect, useRef, useState } from 'react';
import { useStore, apiFetch } from '../store';
import type { SceneObject } from '../types';

interface ContextMenuState {
  x: number;
  y: number;
  objectId: number;
}

function formatBBoxSize(obj: SceneObject): string {
  const { min, max } = obj.bounding_box;
  const size = [0, 1, 2].map(i => (max[i] - min[i]).toFixed(2)).join(' × ');
  return size;
}

function rgbArrayToHex(arr: number[] | undefined): string {
  if (!arr || arr.length < 3) return '#888888';
  const toHex = (v: number) => Math.round(Math.max(0, Math.min(1, v)) * 255).toString(16).padStart(2, '0');
  return `#${toHex(arr[0])}${toHex(arr[1])}${toHex(arr[2])}`;
}

export default function ObjectsPanel() {
  const dispatch = useStore(s => s.dispatch);
  const objects = useStore(s => s.objects);
  const selectedObjectId = useStore(s => s.selectedObjectId);

  const [contextMenu, setContextMenu] = useState<ContextMenuState | null>(null);
  const [renamingId, setRenamingId] = useState<number | null>(null);
  const [renameValue, setRenameValue] = useState('');
  const [showLibrary, setShowLibrary] = useState(false);
  const renameInputRef = useRef<HTMLInputElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    function handleClick(e: MouseEvent) {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setContextMenu(null);
      }
    }
    document.addEventListener('mousedown', handleClick);
    return () => document.removeEventListener('mousedown', handleClick);
  }, []);

  useEffect(() => {
    if (renamingId !== null && renameInputRef.current) {
      renameInputRef.current.focus();
      renameInputRef.current.select();
    }
  }, [renamingId]);

  function handleSelect(id: number) {
    dispatch({ type: 'SELECT_OBJECT', id });
  }

  function handleDoubleClick(id: number) {
    dispatch({ type: 'SELECT_OBJECT', id });
  }

  function handleContextMenu(e: React.MouseEvent, id: number) {
    e.preventDefault();
    setContextMenu({ x: e.clientX, y: e.clientY, objectId: id });
  }

  function startRename(id: number) {
    const obj = objects.find(o => o.id === id);
    if (obj) {
      setRenamingId(id);
      setRenameValue(obj.name);
    }
    setContextMenu(null);
  }

  async function commitRename() {
    if (renamingId === null) return;
    const trimmed = renameValue.trim();
    if (trimmed) {
      try {
        await apiFetch(`/api/objects/${renamingId}`, {
          method: 'PATCH',
          body: JSON.stringify({ name: trimmed }),
        });
        dispatch({ type: 'UPDATE_OBJECT', id: renamingId, patch: { name: trimmed } });
      } catch {}
    }
    setRenamingId(null);
  }

  async function handleDelete(id: number) {
    if (!confirm('确定删除该物体？')) {
      setContextMenu(null);
      return;
    }
    try {
      await apiFetch(`/api/objects/${id}`, { method: 'DELETE' });
      dispatch({ type: 'DELETE_OBJECT', id });
    } catch {}
    setContextMenu(null);
  }

  function isolateObject(id: number) {
    alert(`隔离显示物体 ID: ${id}（功能待实现）`);
    setContextMenu(null);
  }

  async function addFromLibrary() {
    setShowLibrary(false);
    try {
      const newObj = await apiFetch<SceneObject>('/api/objects/add_from_library', {
        method: 'POST',
        body: JSON.stringify({ model_type: 'cube' }),
      });
      dispatch({ type: 'ADD_OBJECT', object: newObj });
    } catch {
      alert('从模型库添加物体失败');
    }
  }

  return (
    <div className="flex flex-col flex-1 min-h-0 border-t border-border">
      <div className="panel-title">场景物体</div>
      <div className="panel-body flex flex-col min-h-0 p-2 gap-2">
        <div className="flex gap-2 items-center">
          <button
            className="btn btn-primary flex-1 text-xs"
            onClick={() => setShowLibrary(v => !v)}
          >
            + 添加物体
          </button>
          <div
            className="text-[10px] text-subtext flex items-center gap-1 px-2 py-1 bg-surface rounded border border-border cursor-help"
            title="点击渲染视图，使用框选或涂抹工具选择场景中的物体区域进行分割"
          >
            ✂ 点击视图选择
          </div>
        </div>

        {showLibrary && (
          <div className="bg-surface rounded p-2 border border-border flex flex-col gap-1 text-xs">
            <div className="text-subtext mb-1">从模型库选择：</div>
            <button className="btn btn-ghost text-left" onClick={() => addFromLibrary()}>
              📦 立方体 (Cube)
            </button>
            <button className="btn btn-ghost text-left" onClick={() => addFromLibrary()}>
              🔵 球体 (Sphere)
            </button>
            <button className="btn btn-ghost text-left" onClick={() => addFromLibrary()}>
              🛢 圆柱体 (Cylinder)
            </button>
            <button className="btn btn-ghost text-left" onClick={() => addFromLibrary()}>
              🔺 圆锥体 (Cone)
            </button>
            <button className="btn btn-ghost text-left" onClick={() => setShowLibrary(false)}>
              ✕ 取消
            </button>
          </div>
        )}

        <div className="flex-1 overflow-y-auto flex flex-col gap-1 min-h-0 pr-1">
          {objects.length === 0 ? (
            <div className="text-subtext text-xs text-center py-6 border border-dashed border-border rounded">
              暂无物体，点击上方按钮添加
            </div>
          ) : (
            objects.map(obj => {
              const isSelected = selectedObjectId === obj.id;
              const isRenaming = renamingId === obj.id;
              const metallic = obj.material?.metallic ?? 0;
              const roughness = obj.material?.roughness ?? 0.5;
              const baseColor = rgbArrayToHex(obj.material?.base_color);

              return (
                <div
                  key={obj.id}
                  className={`
                    relative rounded border cursor-pointer transition-all
                    ${isSelected
                      ? 'bg-orange-500/20 border-orange-500'
                      : 'bg-surface border-border hover:border-accent/60 hover:bg-surface/80'}
                  `}
                  onClick={() => handleSelect(obj.id)}
                  onDoubleClick={() => handleDoubleClick(obj.id)}
                  onContextMenu={(e) => handleContextMenu(e, obj.id)}
                >
                  <div className="p-2 flex flex-col gap-1">
                    <div className="flex items-center gap-2 min-w-0">
                      <span
                        className="w-3 h-3 rounded-sm flex-shrink-0 border border-border"
                        style={{ backgroundColor: baseColor }}
                      />
                      {isRenaming ? (
                        <input
                          ref={renameInputRef}
                          type="text"
                          value={renameValue}
                          className="flex-1 !py-0.5 !text-xs"
                          onChange={(e) => setRenameValue(e.target.value)}
                          onBlur={commitRename}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter') commitRename();
                            if (e.key === 'Escape') setRenamingId(null);
                          }}
                          onClick={(e) => e.stopPropagation()}
                        />
                      ) : (
                        <span className="text-sm font-medium truncate flex-1">{obj.name}</span>
                      )}
                      {isSelected && (
                        <span className="text-[10px] text-orange-400">●</span>
                      )}
                    </div>

                    <div className="text-[10px] text-subtext font-mono">
                      📐 {formatBBoxSize(obj)}
                    </div>

                    <div className="flex items-center gap-3 text-[10px]">
                      <div className="flex items-center gap-1" title={`金属度: ${metallic.toFixed(2)}`}>
                        <span className="inline-block w-3 h-3 rounded" style={{
                          background: `linear-gradient(135deg, #666 0%, #ccc ${(1 - metallic) * 100}%, #eee 100%)`,
                        }} />
                        <span className="text-subtext">M {(metallic * 100).toFixed(0)}%</span>
                      </div>
                      <div className="flex items-center gap-1" title={`粗糙度: ${roughness.toFixed(2)}`}>
                        <span className="inline-block w-3 h-3 rounded" style={{
                          background: `hsl(${200 - roughness * 180}, 50%, ${40 + roughness * 30}%)`,
                          filter: roughness > 0.5 ? 'blur(0.5px)' : 'none',
                        }} />
                        <span className="text-subtext">R {(roughness * 100).toFixed(0)}%</span>
                      </div>
                    </div>

                    <div className="absolute top-1 right-1 opacity-0 group-hover:opacity-100 hover:opacity-100 flex gap-0.5">
                      <button
                        className="text-[10px] px-1 py-0.5 rounded bg-surface hover:bg-border"
                        title="重命名"
                        onClick={(e) => { e.stopPropagation(); startRename(obj.id); }}
                      >
                        ✎
                      </button>
                      <button
                        className="text-[10px] px-1 py-0.5 rounded bg-surface hover:bg-red-500/80 text-red-400"
                        title="删除"
                        onClick={(e) => { e.stopPropagation(); handleDelete(obj.id); }}
                      >
                        🗑
                      </button>
                    </div>
                  </div>
                </div>
              );
            })
          )}
        </div>

        <div className="pt-2 border-t border-border text-[11px] text-subtext flex justify-between">
          <span>共 <span className="text-accent font-semibold">{objects.length}</span> 个物体</span>
          {selectedObjectId !== null && (
            <span>已选: #{selectedObjectId}</span>
          )}
        </div>
      </div>

      {contextMenu && (
        <div
          ref={menuRef}
          className="fixed z-50 bg-surface border border-border rounded shadow-lg py-1 min-w-36 text-sm"
          style={{ left: contextMenu.x, top: contextMenu.y }}
        >
          <button
            className="w-full text-left px-3 py-1.5 hover:bg-border/60 text-xs flex items-center gap-2"
            onClick={() => startRename(contextMenu.objectId)}
          >
            ✎ 重命名
          </button>
          <button
            className="w-full text-left px-3 py-1.5 hover:bg-border/60 text-xs flex items-center gap-2"
            onClick={() => isolateObject(contextMenu.objectId)}
          >
            👁 隔离显示
          </button>
          <div className="border-t border-border my-1" />
          <button
            className="w-full text-left px-3 py-1.5 hover:bg-red-500/20 text-red-400 text-xs flex items-center gap-2"
            onClick={() => handleDelete(contextMenu.objectId)}
          >
            🗑 删除
          </button>
        </div>
      )}
    </div>
  );
}
