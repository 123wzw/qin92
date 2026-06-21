import { useState, useRef } from 'react';
import { useStore, apiFetch } from '../store';
import type { LightSource } from '../types';

export default function LightingPanel() {
  const dispatch = useStore(s => s.dispatch);
  const lights = useStore(s => s.lights);
  const selectedLightId = useStore(s => s.selectedLightId);

  const [hdriPath, setHdriPath] = useState('');
  const [hdriIntensity, setHdriIntensity] = useState(1);
  const [hdriRotation, setHdriRotation] = useState(0);
  const [hdriEnabled, setHdriEnabled] = useState(true);

  const [ambient, setAmbient] = useState(0.2);
  const [exposure, setExposure] = useState(1);
  const [gamma, setGamma] = useState(2.2);

  const hdriFileRef = useRef<HTMLInputElement>(null);

  const selectedLight = lights.find(l => l.id === selectedLightId) || null;

  async function handleHdriUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    const formData = new FormData();
    formData.append('file', file);
    try {
      const res = await apiFetch('/api/hdri/upload', {
        method: 'POST',
        body: formData,
        headers: {},
      });
      setHdriPath(res.path || file.name);
    } catch (err) {
      console.error('HDRI upload failed:', err);
    }
  }

  async function addLight(type: string) {
    try {
      const light = await apiFetch('/api/lights/add', {
        method: 'POST',
        body: JSON.stringify({
          type,
          position: [0, 2, 0],
          intensity: 1,
          color: [1, 1, 1],
        }),
      });
      dispatch({ type: 'ADD_LIGHT', light });
    } catch (err) {
      console.error('Add light failed:', err);
    }
  }

  function selectLight(id: number) {
    dispatch({ type: 'SELECT_LIGHT', id });
  }

  async function updateLight(id: number, patch: Partial<LightSource>) {
    try {
      await apiFetch(`/api/lights/${id}`, {
        method: 'PATCH',
        body: JSON.stringify(patch),
      });
      dispatch({ type: 'UPDATE_LIGHT', id, patch });
    } catch (err) {
      console.error('Update light failed:', err);
    }
  }

  async function deleteLight(id: number) {
    try {
      await apiFetch(`/api/lights/${id}`, { method: 'DELETE' });
      dispatch({ type: 'DELETE_LIGHT', id });
    } catch (err) {
      console.error('Delete light failed:', err);
    }
  }

  function rgbToHex(rgb: number[]): string {
    const r = Math.round(Math.min(1, rgb[0]) * 255);
    const g = Math.round(Math.min(1, rgb[1]) * 255);
    const b = Math.round(Math.min(1, rgb[2]) * 255);
    return `#${r.toString(16).padStart(2, '0')}${g.toString(16).padStart(2, '0')}${b.toString(16).padStart(2, '0')}`;
  }

  function hexToRgb(hex: string): number[] {
    const r = parseInt(hex.slice(1, 3), 16) / 255;
    const g = parseInt(hex.slice(3, 5), 16) / 255;
    const b = parseInt(hex.slice(5, 7), 16) / 255;
    return [r, g, b];
  }

  function getLightIcon(type: string) {
    switch (type) {
      case 'point':
        return (
          <svg className="w-4 h-4" viewBox="0 0 24 24" fill="currentColor">
            <circle cx="12" cy="12" r="5" />
          </svg>
        );
      case 'area':
        return (
          <svg className="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <rect x="4" y="6" width="16" height="12" rx="1" />
          </svg>
        );
      case 'directional':
        return (
          <svg className="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <circle cx="6" cy="12" r="2" />
            <path d="M8 12l12-4M8 12l12 4M8 12h6" />
          </svg>
        );
      default:
        return null;
    }
  }

  function getLightTypeName(type: string) {
    switch (type) {
      case 'point': return '点光源';
      case 'area': return '面光源';
      case 'directional': return '方向光';
      default: return type;
    }
  }

  return (
    <div className="flex flex-col border-b border-border bg-panel">
      <div className="panel-title">光照</div>
      <div className="panel-body flex flex-col gap-4 overflow-y-auto max-h-96">

        <section className="space-y-2">
          <div className="text-xs font-medium text-subtext">HDRI</div>

          <div className="flex gap-2 items-center">
            <input
              ref={hdriFileRef}
              type="file"
              accept=".hdr,.exr,.jpg,.png"
              onChange={handleHdriUpload}
              className="hidden"
            />
            <button
              className="btn btn-ghost flex-1"
              onClick={() => hdriFileRef.current?.click()}
            >
              上传 HDRI
            </button>
            <label className="flex items-center gap-1.5 cursor-pointer text-xs">
              <span className="text-subtext">启用</span>
              <input
                type="checkbox"
                checked={hdriEnabled}
                onChange={(e) => setHdriEnabled(e.target.checked)}
                className="accent-accent w-4 h-4"
              />
            </label>
          </div>

          {hdriPath && (
            <div className="text-xs text-subtext truncate bg-surface px-2 py-1 rounded border border-border">
              {hdriPath}
            </div>
          )}

          <div className="property-row">
            <label className="property-label">Intensity</label>
            <input
              type="range"
              min="0"
              max="5"
              step="0.01"
              value={hdriIntensity}
              onChange={(e) => setHdriIntensity(parseFloat(e.target.value))}
              className="col-span-1"
            />
            <span className="text-xs text-right tabular-nums">{hdriIntensity.toFixed(2)}</span>
          </div>

          <div className="property-row">
            <label className="property-label">Rotation</label>
            <input
              type="range"
              min="0"
              max="360"
              step="1"
              value={hdriRotation}
              onChange={(e) => setHdriRotation(parseInt(e.target.value))}
              className="col-span-1"
            />
            <span className="text-xs text-right tabular-nums">{hdriRotation}°</span>
          </div>
        </section>

        <section className="space-y-2">
          <div className="text-xs font-medium text-subtext">场景光源</div>
          <div className="flex flex-col gap-1 max-h-32 overflow-y-auto border border-border rounded">
            {lights.length === 0 ? (
              <div className="text-xs text-subtext p-2 text-center">暂无光源</div>
            ) : (
              lights.map(light => (
                <div
                  key={light.id}
                  className={`flex items-center gap-2 px-2 py-1.5 cursor-pointer transition-colors ${
                    selectedLightId === light.id ? 'bg-accent/20' : 'hover:bg-surface'
                  }`}
                  onClick={() => selectLight(light.id)}
                >
                  <span className={selectedLightId === light.id ? 'text-accent' : 'text-subtext'}>
                    {getLightIcon(light.type)}
                  </span>
                  <div
                    className="w-4 h-4 rounded border border-border"
                    style={{ backgroundColor: rgbToHex(light.color) }}
                  />
                  <span className="text-xs flex-1">{getLightTypeName(light.type)}</span>
                  <span className="text-xs text-subtext tabular-nums">{light.intensity.toFixed(1)}</span>
                </div>
              ))
            )}
          </div>
        </section>

        <section className="space-y-2">
          <div className="text-xs font-medium text-subtext">添加光源</div>
          <div className="grid grid-cols-3 gap-1.5">
            <button className="btn btn-ghost text-xs" onClick={() => addLight('point')}>
              + 点光源
            </button>
            <button className="btn btn-ghost text-xs" onClick={() => addLight('area')}>
              + 面光源
            </button>
            <button className="btn btn-ghost text-xs" onClick={() => addLight('directional')}>
              + 方向光
            </button>
          </div>
        </section>

        {selectedLight && (
          <section className="space-y-2 p-2 bg-surface rounded border border-border">
            <div className="text-xs font-medium text-accent">
              属性: {getLightTypeName(selectedLight.type)} #{selectedLight.id}
            </div>

            <div className="space-y-1">
              <div className="text-xs text-subtext">Position</div>
              <div className="grid grid-cols-3 gap-1.5">
                <div>
                  <label className="text-xs text-subtext">X</label>
                  <input
                    type="number"
                    step="0.1"
                    value={selectedLight.position[0]}
                    onChange={(e) => {
                      const pos = [...selectedLight.position];
                      pos[0] = parseFloat(e.target.value) || 0;
                      updateLight(selectedLight.id, { position: pos });
                    }}
                  />
                </div>
                <div>
                  <label className="text-xs text-subtext">Y</label>
                  <input
                    type="number"
                    step="0.1"
                    value={selectedLight.position[1]}
                    onChange={(e) => {
                      const pos = [...selectedLight.position];
                      pos[1] = parseFloat(e.target.value) || 0;
                      updateLight(selectedLight.id, { position: pos });
                    }}
                  />
                </div>
                <div>
                  <label className="text-xs text-subtext">Z</label>
                  <input
                    type="number"
                    step="0.1"
                    value={selectedLight.position[2]}
                    onChange={(e) => {
                      const pos = [...selectedLight.position];
                      pos[2] = parseFloat(e.target.value) || 0;
                      updateLight(selectedLight.id, { position: pos });
                    }}
                  />
                </div>
              </div>
            </div>

            <div className="property-row">
              <label className="property-label">Intensity</label>
              <input
                type="range"
                min="0"
                max="10"
                step="0.01"
                value={selectedLight.intensity}
                onChange={(e) => updateLight(selectedLight.id, { intensity: parseFloat(e.target.value) })}
                className="col-span-1"
              />
              <span className="text-xs text-right tabular-nums">{selectedLight.intensity.toFixed(2)}</span>
            </div>

            <div className="property-row">
              <label className="property-label">Color</label>
              <input
                type="color"
                value={rgbToHex(selectedLight.color)}
                onChange={(e) => updateLight(selectedLight.id, { color: hexToRgb(e.target.value) })}
                className="col-span-2 h-7 w-full p-0 border border-border rounded cursor-pointer bg-transparent"
              />
            </div>

            {selectedLight.type === 'area' && (
              <div className="property-row">
                <label className="property-label">Radius</label>
                <input
                  type="range"
                  min="0.1"
                  max="10"
                  step="0.1"
                  value={selectedLight.radius || 0.5}
                  onChange={(e) => updateLight(selectedLight.id, { radius: parseFloat(e.target.value) })}
                  className="col-span-1"
                />
                <span className="text-xs text-right tabular-nums">
                  {(selectedLight.radius || 0.5).toFixed(1)}
                </span>
              </div>
            )}

            <button
              className="btn btn-danger w-full mt-2"
              onClick={() => deleteLight(selectedLight.id)}
            >
              删除光源
            </button>
          </section>
        )}

        <section className="space-y-2">
          <div className="text-xs font-medium text-subtext">后期处理</div>

          <div className="property-row">
            <label className="property-label">Ambient</label>
            <input
              type="range"
              min="0"
              max="1"
              step="0.01"
              value={ambient}
              onChange={(e) => setAmbient(parseFloat(e.target.value))}
              className="col-span-1"
            />
            <span className="text-xs text-right tabular-nums">{ambient.toFixed(2)}</span>
          </div>

          <div className="property-row">
            <label className="property-label">Exposure</label>
            <input
              type="range"
              min="0.1"
              max="5"
              step="0.01"
              value={exposure}
              onChange={(e) => setExposure(parseFloat(e.target.value))}
              className="col-span-1"
            />
            <span className="text-xs text-right tabular-nums">{exposure.toFixed(2)}</span>
          </div>

          <div className="property-row">
            <label className="property-label">Gamma</label>
            <input
              type="range"
              min="1"
              max="4"
              step="0.01"
              value={gamma}
              onChange={(e) => setGamma(parseFloat(e.target.value))}
              className="col-span-1"
            />
            <span className="text-xs text-right tabular-nums">{gamma.toFixed(2)}</span>
          </div>
        </section>

      </div>
    </div>
  );
}
