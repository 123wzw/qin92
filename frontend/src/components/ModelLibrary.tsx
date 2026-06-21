import { useState, useRef } from 'react';
import { useStore, apiFetch } from '../store';

type Category = 'all' | 'furniture' | 'vehicle' | 'plant' | 'architecture' | 'decoration' | 'primitive';

interface ModelItem {
  id: string;
  name: string;
  category: Exclude<Category, 'all'>;
  color: string;
  icon: JSX.Element;
}

const CATEGORIES: { key: Category; label: string }[] = [
  { key: 'all', label: '全部' },
  { key: 'furniture', label: '家具' },
  { key: 'vehicle', label: '车辆' },
  { key: 'plant', label: '植物' },
  { key: 'architecture', label: '建筑' },
  { key: 'decoration', label: '装饰' },
  { key: 'primitive', label: '基础体' },
];

const MODELS: ModelItem[] = [
  { id: 'chair', name: '椅子', category: 'furniture', color: '#8B5A2B', icon: iconChair() },
  { id: 'table', name: '桌子', category: 'furniture', color: '#A0522D', icon: iconTable() },
  { id: 'sofa', name: '沙发', category: 'furniture', color: '#4A5568', icon: iconSofa() },
  { id: 'bed', name: '床', category: 'furniture', color: '#744210', icon: iconBed() },
  { id: 'cabinet', name: '柜子', category: 'furniture', color: '#6B4423', icon: iconCabinet() },
  { id: 'lamp', name: '台灯', category: 'furniture', color: '#D69E2E', icon: iconLamp() },
  { id: 'car', name: '轿车', category: 'vehicle', color: '#2B6CB0', icon: iconCar() },
  { id: 'truck', name: '卡车', category: 'vehicle', color: '#C53030', icon: iconTruck() },
  { id: 'bicycle', name: '自行车', category: 'vehicle', color: '#2F855A', icon: iconBike() },
  { id: 'tree', name: '树', category: 'plant', color: '#276749', icon: iconTree() },
  { id: 'bush', name: '灌木', category: 'plant', color: '#48BB78', icon: iconBush() },
  { id: 'flower', name: '花卉', category: 'plant', color: '#ED64A6', icon: iconFlower() },
  { id: 'house', name: '房屋', category: 'architecture', color: '#E2E8F0', icon: iconHouse() },
  { id: 'wall', name: '墙', category: 'architecture', color: '#A0AEC0', icon: iconWall() },
  { id: 'door', name: '门', category: 'architecture', color: '#744210', icon: iconDoor() },
  { id: 'window', name: '窗户', category: 'architecture', color: '#63B3ED', icon: iconWindow() },
  { id: 'vase', name: '花瓶', category: 'decoration', color: '#9F7AEA', icon: iconVase() },
  { id: 'painting', name: '装饰画', category: 'decoration', color: '#F6AD55', icon: iconPainting() },
  { id: 'statue', name: '雕像', category: 'decoration', color: '#CBD5E0', icon: iconStatue() },
  { id: 'cube', name: '立方体', category: 'primitive', color: '#4299E1', icon: iconCube() },
  { id: 'sphere', name: '球体', category: 'primitive', color: '#ED8936', icon: iconSphere() },
  { id: 'cylinder', name: '圆柱', category: 'primitive', color: '#9F7AEA', icon: iconCylinder() },
  { id: 'cone', name: '圆锥', category: 'primitive', color: '#48BB78', icon: iconCone() },
  { id: 'torus', name: '圆环', category: 'primitive', color: '#F56565', icon: iconTorus() },
];

function iconChair() {
  return <svg viewBox="0 0 48 48" fill="currentColor"><path d="M12 16h24v8H12zM14 24h20v8H14zM16 32h4v10h-4zM28 32h4v10h-4z"/></svg>;
}
function iconTable() {
  return <svg viewBox="0 0 48 48" fill="currentColor"><rect x="6" y="14" width="36" height="4"/><rect x="10" y="18" width="4" height="24"/><rect x="34" y="18" width="4" height="24"/></svg>;
}
function iconSofa() {
  return <svg viewBox="0 0 48 48" fill="currentColor"><path d="M6 22h36v14H6zM8 16h32v6H8zM12 36v6h24v-6z"/></svg>;
}
function iconBed() {
  return <svg viewBox="0 0 48 48" fill="currentColor"><rect x="4" y="28" width="40" height="8"/><rect x="4" y="20" width="12" height="8"/><circle cx="34" cy="30" r="4"/></svg>;
}
function iconCabinet() {
  return <svg viewBox="0 0 48 48" fill="currentColor"><rect x="8" y="6" width="32" height="36"/><path d="M24 6v36M16 22h2M30 22h2M16 30h2M30 30h2"/></svg>;
}
function iconLamp() {
  return <svg viewBox="0 0 48 48" fill="currentColor"><path d="M16 6l8 14h8L24 6zM22 20h4v18h-4zM14 38h20v4H14z"/></svg>;
}
function iconCar() {
  return <svg viewBox="0 0 48 48" fill="currentColor"><path d="M6 30l4-10h28l4 10v6H6z"/><circle cx="14" cy="36" r="4"/><circle cx="34" cy="36" r="4"/></svg>;
}
function iconTruck() {
  return <svg viewBox="0 0 48 48" fill="currentColor"><path d="M4 26h24v10H4zM28 20h12v16H28z"/><circle cx="12" cy="38" r="4"/><circle cx="24" cy="38" r="3"/><circle cx="36" cy="38" r="4"/></svg>;
}
function iconBike() {
  return <svg viewBox="0 0 48 48" fill="none" stroke="currentColor" strokeWidth="3"><circle cx="12" cy="36" r="7"/><circle cx="36" cy="36" r="7"/><path d="M12 36l12-20h8l4 20M20 20l-4 16"/></svg>;
}
function iconTree() {
  return <svg viewBox="0 0 48 48" fill="currentColor"><circle cx="24" cy="18" r="12"/><circle cx="14" cy="22" r="8"/><circle cx="34" cy="22" r="8"/><rect x="21" y="28" width="6" height="14"/></svg>;
}
function iconBush() {
  return <svg viewBox="0 0 48 48" fill="currentColor"><circle cx="14" cy="32" r="8"/><circle cx="24" cy="26" r="10"/><circle cx="34" cy="32" r="8"/><rect x="6" y="40" width="36" height="4"/></svg>;
}
function iconFlower() {
  return <svg viewBox="0 0 48 48" fill="currentColor"><circle cx="24" cy="14" r="4"/><circle cx="16" cy="18" r="5"/><circle cx="32" cy="18" r="5"/><circle cx="18" cy="10" r="5"/><circle cx="30" cy="10" r="5"/><rect x="22" y="18" width="4" height="24"/></svg>;
}
function iconHouse() {
  return <svg viewBox="0 0 48 48" fill="currentColor"><path d="M6 24l18-16 18 16v18H6z"/><rect x="20" y="30" width="8" height="12"/></svg>;
}
function iconWall() {
  return <svg viewBox="0 0 48 48" fill="currentColor"><rect x="4" y="8" width="40" height="32"/><path d="M4 18h40M14 8v10M26 18v22M36 8v10M10 28v12M34 28v12"/></svg>;
}
function iconDoor() {
  return <svg viewBox="0 0 48 48" fill="currentColor"><rect x="12" y="4" width="24" height="40" rx="2"/><circle cx="31" cy="26" r="2"/></svg>;
}
function iconWindow() {
  return <svg viewBox="0 0 48 48" fill="none" stroke="currentColor" strokeWidth="3"><rect x="6" y="8" width="36" height="28"/><path d="M6 22h36M24 8v22"/></svg>;
}
function iconVase() {
  return <svg viewBox="0 0 48 48" fill="currentColor"><path d="M16 4h16v4l-2 4 6 10c0 10-8 18-12 18s-12-8-12-18l6-10-2-4z"/></svg>;
}
function iconPainting() {
  return <svg viewBox="0 0 48 48" fill="none" stroke="currentColor" strokeWidth="3"><rect x="4" y="8" width="40" height="32"/><path d="M4 8l10 12 8-6 6 10 10-8v18H4z"/></svg>;
}
function iconStatue() {
  return <svg viewBox="0 0 48 48" fill="currentColor"><circle cx="24" cy="12" r="6"/><path d="M16 20h16l-2 8-1 14h-10l-1-14z"/><rect x="8" y="42" width="32" height="4"/></svg>;
}
function iconCube() {
  return <svg viewBox="0 0 48 48" fill="none" stroke="currentColor" strokeWidth="2.5"><path d="M24 4l18 10v20L24 44 6 34V14z"/><path d="M6 14l18 10 18-10M24 24v20"/></svg>;
}
function iconSphere() {
  return <svg viewBox="0 0 48 48" fill="none" stroke="currentColor" strokeWidth="2.5"><circle cx="24" cy="24" r="18"/><ellipse cx="24" cy="24" rx="18" ry="6"/><path d="M24 6c6 6 6 30 0 36M24 6c-6 6-6 30 0 36"/></svg>;
}
function iconCylinder() {
  return <svg viewBox="0 0 48 48" fill="none" stroke="currentColor" strokeWidth="2.5"><ellipse cx="24" cy="8" rx="16" ry="5"/><path d="M8 8v32c0 2.8 7.2 5 16 5s16-2.2 16-5V8"/><ellipse cx="24" cy="40" rx="16" ry="5"/></svg>;
}
function iconCone() {
  return <svg viewBox="0 0 48 48" fill="none" stroke="currentColor" strokeWidth="2.5"><path d="M24 4L8 40h32z"/><ellipse cx="24" cy="40" rx="16" ry="5"/></svg>;
}
function iconTorus() {
  return <svg viewBox="0 0 48 48" fill="none" stroke="currentColor" strokeWidth="2.5"><ellipse cx="24" cy="24" rx="18" ry="8"/><ellipse cx="24" cy="24" rx="8" ry="3"/></svg>;
}

export default function ModelLibrary() {
  const dispatch = useStore(s => s.dispatch);

  const [search, setSearch] = useState('');
  const [category, setCategory] = useState<Category>('all');
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const [placingId, setPlacingId] = useState<string | null>(null);
  const [importing, setImporting] = useState(false);

  const importFileRef = useRef<HTMLInputElement>(null);

  const filtered = MODELS.filter(m => {
    const matchCat = category === 'all' || m.category === category;
    const matchSearch = !search || m.name.toLowerCase().includes(search.toLowerCase());
    return matchCat && matchSearch;
  });

  async function placeModel(model: ModelItem) {
    setPlacingId(model.id);
    try {
      const obj = await apiFetch('/api/model/place', {
        method: 'POST',
        body: JSON.stringify({
          model_id: model.id,
          name: model.name,
          position: [0, 0, 0],
        }),
      });
      dispatch({ type: 'ADD_OBJECT', object: obj });
    } catch (err) {
      console.error('Place model failed:', err);
    } finally {
      setPlacingId(null);
    }
  }

  async function handleImportModel(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setImporting(true);
    const formData = new FormData();
    formData.append('file', file);
    try {
      const obj = await apiFetch('/api/model/import', {
        method: 'POST',
        body: formData,
        headers: {},
      });
      dispatch({ type: 'ADD_OBJECT', object: obj });
    } catch (err) {
      console.error('Import model failed:', err);
    } finally {
      setImporting(false);
      if (importFileRef.current) importFileRef.current.value = '';
    }
  }

  return (
    <div className="flex flex-col flex-1 min-h-0 bg-panel border-t border-border">
      <div className="panel-title">模型库</div>

      <div className="p-3 flex flex-col gap-2 border-b border-border shrink-0">
        <div className="relative">
          <svg
            className="absolute left-2.5 top-1/2 -translate-y-1/2 w-3.5 h-3.5 text-subtext"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
          >
            <circle cx="11" cy="11" r="8" />
            <path d="M21 21l-4.35-4.35" />
          </svg>
          <input
            type="text"
            placeholder="搜索模型..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            className="pl-8 w-full"
          />
        </div>
        <div className="flex flex-wrap gap-1">
          {CATEGORIES.map(cat => (
            <button
              key={cat.key}
              className={`px-2 py-0.5 text-[11px] rounded transition-colors ${
                category === cat.key
                  ? 'bg-accent text-black font-medium'
                  : 'bg-surface text-subtext hover:bg-border hover:text-text'
              }`}
              onClick={() => setCategory(cat.key)}
            >
              {cat.label}
            </button>
          ))}
        </div>
      </div>

      <div className="flex-1 overflow-y-auto p-2">
        {filtered.length === 0 ? (
          <div className="text-xs text-subtext text-center py-8">
            未找到匹配的模型
          </div>
        ) : (
          <div className="grid grid-cols-3 gap-2">
            {filtered.map(model => (
              <div
                key={model.id}
                className={`relative group rounded border transition-all cursor-pointer overflow-hidden ${
                  hoveredId === model.id
                    ? 'border-accent scale-[1.03] shadow-lg shadow-accent/20 z-10'
                    : 'border-border bg-surface hover:border-subtext'
                }`}
                onMouseEnter={() => setHoveredId(model.id)}
                onMouseLeave={() => setHoveredId(null)}
                onClick={() => placeModel(model)}
              >
                <div
                  className="aspect-square flex items-center justify-center p-3 transition-transform"
                  style={{ backgroundColor: `${model.color}22` }}
                >
                  <div
                    className="w-full h-full flex items-center justify-center transition-transform duration-200"
                    style={{
                      color: model.color,
                      transform: hoveredId === model.id ? 'scale(1.15)' : 'scale(1)',
                    }}
                  >
                    {model.icon}
                  </div>
                </div>

                <div className="px-2 py-1.5 border-t border-border bg-panel/80">
                  <div className="text-[11px] truncate text-center">{model.name}</div>
                </div>

                {hoveredId === model.id && (
                  <button
                    className={`absolute inset-0 flex items-center justify-center transition-opacity ${
                      placingId === model.id ? 'opacity-100' : 'opacity-0 group-hover:opacity-100'
                    }`}
                    onClick={(e) => {
                      e.stopPropagation();
                      placeModel(model);
                    }}
                    disabled={placingId === model.id}
                  >
                    <div className="absolute inset-0 bg-black/60" />
                    <div className="relative flex flex-col items-center gap-1.5">
                      {placingId === model.id ? (
                        <svg className="w-6 h-6 text-accent animate-spin" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                          <path d="M21 12a9 9 0 11-6.22-8.56" strokeLinecap="round"/>
                        </svg>
                      ) : (
                        <>
                          <div className="w-9 h-9 rounded-full bg-accent text-black flex items-center justify-center shadow-lg">
                            <svg className="w-5 h-5" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3">
                              <path d="M12 5v14M5 12h14" strokeLinecap="round" />
                            </svg>
                          </div>
                          <span className="text-[11px] font-medium text-white bg-black/50 px-2 py-0.5 rounded">
                            快速添加
                          </span>
                        </>
                      )}
                    </div>
                  </button>
                )}
              </div>
            ))}
          </div>
        )}
      </div>

      <div className="p-3 border-t border-border shrink-0">
        <input
          ref={importFileRef}
          type="file"
          accept=".glb,.gltf,.obj,.fbx"
          onChange={handleImportModel}
          className="hidden"
        />
        <button
          className="btn btn-ghost w-full flex items-center justify-center gap-2"
          onClick={() => importFileRef.current?.click()}
          disabled={importing}
        >
          {importing ? (
            <>
              <svg className="w-4 h-4 animate-spin" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M21 12a9 9 0 11-6.22-8.56" strokeLinecap="round"/>
              </svg>
              导入中...
            </>
          ) : (
            <>
              <svg className="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M4 16v2a2 2 0 002 2h12a2 2 0 002-2v-2M7 10l5-5 5 5M12 5v12" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
              导入自定义模型 (GLB / OBJ)
            </>
          )}
        </button>
      </div>
    </div>
  );
}
