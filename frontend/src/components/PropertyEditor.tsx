import { useState, useEffect } from 'react';
import { useStore, apiFetch } from '../store';
import type { Material } from '../types';

type Vec3InputProps = {
  label: string;
  values: [number, number, number];
  step?: number;
  onChange: (values: [number, number, number]) => void;
};

function Vec3Input({ label, values, step = 0.01, onChange }: Vec3InputProps) {
  function handleChange(idx: number, raw: string) {
    const v = parseFloat(raw);
    if (isNaN(v)) return;
    const next: [number, number, number] = [...values] as [number, number, number];
    next[idx] = v;
    onChange(next);
  }

  function stepValue(idx: number, delta: number) {
    const next: [number, number, number] = [...values] as [number, number, number];
    next[idx] = +(next[idx] + delta).toFixed(4);
    onChange(next);
  }

  return (
    <div className="py-1.5">
      <div className="text-subtext text-xs mb-1 font-medium">{label}</div>
      <div className="grid grid-cols-3 gap-1">
        {['X', 'Y', 'Z'].map((axis, i) => (
          <div key={axis} className="flex items-center border border-border rounded overflow-hidden bg-surface">
            <button
              type="button"
              className="px-1.5 text-[10px] bg-border hover:bg-accent/30 text-subtext hover:text-accent"
              onClick={() => stepValue(i, -step)}
            >
              −
            </button>
            <input
              type="number"
              step={step}
              value={values[i]}
              className="!border-0 !rounded-none !px-1 !py-1 !bg-surface text-xs font-mono text-center"
              onChange={(e) => handleChange(i, e.target.value)}
            />
            <button
              type="button"
              className="px-1.5 text-[10px] hover:bg-accent/30 text-subtext hover:text-accent"
              onClick={() => stepValue(i, step)}
            >
              +
            </button>
          </div>
        ))}
      </div>
    </div>
  );
}

type SliderProps = {
  label: string;
  value: number;
  min?: number;
  max?: number;
  step?: number;
  onChange: (v: number) => void;
};

function Slider({ label, value, min = 0, max = 1, step = 0.01, onChange }: SliderProps) {
  return (
    <div className="py-1.5">
      <div className="flex justify-between items-center mb-1">
        <span className="text-subtext text-xs">{label}</span>
        <span className="text-xs font-mono text-accent">{value.toFixed(2)}</span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
      />
    </div>
  );
}

type CollapsibleCardProps = {
  title: string;
  defaultOpen?: boolean;
  children: React.ReactNode;
  badge?: string;
};

function CollapsibleCard({ title, defaultOpen = true, children, badge }: CollapsibleCardProps) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div className="border border-border rounded overflow-hidden">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="w-full flex items-center justify-between px-3 py-2 bg-surface hover:bg-border/40 transition-colors"
      >
        <div className="flex items-center gap-2">
          <span
            className="transition-transform duration-200 text-subtext text-xs inline-block"
            style={{ transform: open ? 'rotate(90deg)' : 'rotate(0deg)' }}
          >
            ▶
          </span>
          <span className="text-xs font-semibold">{title}</span>
          {badge && (
            <span className="text-[10px] px-1.5 py-0.5 bg-accent/20 text-accent rounded font-mono">{badge}</span>
          )}
        </div>
      </button>
      {open && (
        <div className="px-3 pb-3 pt-1 border-t border-border bg-surface/50">
          {children}
        </div>
      )}
    </div>
  );
}

type ToggleProps = {
  checked: boolean;
  onChange: (v: boolean) => void;
  label: string;
};

function Toggle({ checked, onChange, label }: ToggleProps) {
  return (
    <label className="flex items-center justify-between py-1.5">
      <span className="text-subtext text-xs">{label}</span>
      <button
        type="button"
        onClick={() => onChange(!checked)}
        className={`w-9 h-5 rounded-full transition-colors relative ${checked ? 'bg-accent' : 'bg-border'}`}
      >
        <span
          className={`absolute top-0.5 w-4 h-4 bg-white rounded-full transition-all duration-200 ${
            checked ? 'left-[18px]' : 'left-0.5'
          }`}
        />
      </button>
    </label>
  );
}

function arrayToHex(arr: number[] | undefined): string {
  if (!arr || arr.length < 3) return '#888888';
  const toHex = (v: number) => Math.round(Math.max(0, Math.min(1, v)) * 255).toString(16).padStart(2, '0');
  return `#${toHex(arr[0])}${toHex(arr[1])}${toHex(arr[2])}`;
}

function hexToArray(hex: string): [number, number, number] {
  const h = hex.replace('#', '');
  const r = parseInt(h.substring(0, 2), 16) / 255;
  const g = parseInt(h.substring(2, 4), 16) / 255;
  const b = parseInt(h.substring(4, 6), 16) / 255;
  return [r, g, b];
}

function getTransformComponents(transform: number[][]): {
  position: [number, number, number];
  rotation: [number, number, number];
  scale: [number, number, number];
} {
  let position: [number, number, number] = [0, 0, 0];
  let rotation: [number, number, number] = [0, 0, 0];
  let scale: [number, number, number] = [1, 1, 1];

  if (transform && transform.length >= 4) {
    position = [transform[0][3], transform[1][3], transform[2][3]];
    const sx = Math.hypot(transform[0][0], transform[1][0], transform[2][0]);
    const sy = Math.hypot(transform[0][1], transform[1][1], transform[2][1]);
    const sz = Math.hypot(transform[0][2], transform[1][2], transform[2][2]);
    scale = [sx, sy, sz];
    const r00 = transform[0][0] / sx;
    const r01 = transform[0][1] / sy;
    const r02 = transform[0][2] / sz;
    const r10 = transform[1][0] / sx;
    const r11 = transform[1][1] / sy;
    const r12 = transform[1][2] / sz;
    const r20 = transform[2][0] / sx;
    const r21 = transform[2][1] / sy;
    const r22 = transform[2][2] / sz;
    const rx = Math.atan2(-r21, r22);
    const ry = Math.asin(r20);
    const rz = Math.atan2(-r10, r00);
    rotation = [rx, ry, rz];
  }
  return { position, rotation, scale };
}

function composeTransform(
  position: [number, number, number],
  rotation: [number, number, number],
  scale: [number, number, number],
): number[][] {
  const cx = Math.cos(rotation[0]);
  const sx = Math.sin(rotation[0]);
  const cy = Math.cos(rotation[1]);
  const sy = Math.sin(rotation[1]);
  const cz = Math.cos(rotation[2]);
  const sz = Math.sin(rotation[2]);

  const R = [
    [cy * cz, sx * sy * cz - cx * sz, cx * sy * cz + sx * sz],
    [cy * sz, sx * sy * sz + cx * cz, cx * sy * sz - sx * cz],
    [-sy, sx * cy, cx * cy],
  ];

  return [
    [R[0][0] * scale[0], R[0][1] * scale[1], R[0][2] * scale[2], position[0]],
    [R[1][0] * scale[0], R[1][1] * scale[1], R[1][2] * scale[2], position[1]],
    [R[2][0] * scale[0], R[2][1] * scale[1], R[2][2] * scale[2], position[2]],
    [0, 0, 0, 1],
  ];
}

const SEMANTIC_LABELS = [
  { value: 'object', label: '物体' },
  { value: 'person', label: '人物' },
  { value: 'vehicle', label: '车辆' },
  { value: 'building', label: '建筑' },
  { value: 'vegetation', label: '植被' },
  { value: 'other', label: '其他' },
];

const LIGHT_TYPES = [
  { value: 'point', label: '点光源' },
  { value: 'directional', label: '方向光' },
  { value: 'spot', label: '聚光灯' },
  { value: 'area', label: '面光源' },
];

export default function PropertyEditor() {
  const dispatch = useStore((s) => s.dispatch);
  const selectedObjectId = useStore((s) => s.selectedObjectId);
  const selectedLightId = useStore((s) => s.selectedLightId);
  const objects = useStore((s) => s.objects);
  const lights = useStore((s) => s.lights);

  const selectedObject = objects.find((o) => o.id === selectedObjectId) || null;
  const selectedLight = lights.find((l) => l.id === selectedLightId) || null;

  const [position, setPosition] = useState<[number, number, number]>([0, 0, 0]);
  const [rotation, setRotation] = useState<[number, number, number]>([0, 0, 0]);
  const [scale, setScale] = useState<[number, number, number]>([1, 1, 1]);
  const [material, setMaterial] = useState<Material | null>(null);
  const [semantic, setSemantic] = useState<string>('object');
  const [materialDirty, setMaterialDirty] = useState(false);

  useEffect(() => {
    if (!selectedObject) return;
    const comps = getTransformComponents(selectedObject.transform);
    setPosition(comps.position);
    setRotation(comps.rotation);
    setScale(comps.scale);
    setMaterial(selectedObject.material);
    setSemantic((selectedObject as any).semantic_label || 'object');
    setMaterialDirty(false);
  }, [selectedObjectId]);

  useEffect(() => {
    if (!selectedObject || !materialDirty) return;
    const t = setTimeout(async () => {
      try {
        await apiFetch(`/api/objects/${selectedObject.id}/material`, {
          method: 'POST',
          body: JSON.stringify(material),
        });
        dispatch({ type: 'UPDATE_OBJECT', id: selectedObject.id, patch: { material: material! } });
        setMaterialDirty(false);
      } catch {}
    }, 300);
    return () => clearTimeout(t);
  }, [material, materialDirty, selectedObject, dispatch]);

  async function updateTransform(
    newPosition: [number, number, number],
    newRotation: [number, number, number],
    newScale: [number, number, number],
  ) {
    if (!selectedObject) return;
    const newTransform = composeTransform(newPosition, newRotation, newScale);
    try {
      await apiFetch(`/api/objects/${selectedObject.id}`, {
        method: 'PATCH',
        body: JSON.stringify({ transform: newTransform }),
      });
      dispatch({ type: 'UPDATE_OBJECT', id: selectedObject.id, patch: { transform: newTransform } });
    } catch {}
  }

  async function updateSemantic(label: string) {
    setSemantic(label);
    if (!selectedObject) return;
    try {
      await apiFetch(`/api/objects/${selectedObject.id}`, {
        method: 'PATCH',
        body: JSON.stringify({ semantic_label: label }),
      });
      dispatch({ type: 'UPDATE_OBJECT', id: selectedObject.id, patch: { semantic_label: label } as any });
    } catch {}
  }

  if (selectedObject) {
    const mat = material || selectedObject.material;

    return (
      <div className="flex flex-col min-h-0">
        <div className="panel-title">属性</div>
        <div className="panel-body flex flex-col gap-3 overflow-y-auto">
          <div className="bg-surface/50 rounded px-3 py-2 border border-border">
            <div className="text-subtext text-[10px] uppercase tracking-wider">当前物体</div>
            <div className="text-sm font-semibold truncate" title={selectedObject.name}>
              {selectedObject.name}
            </div>
            <div className="text-[10px] text-subtext font-mono">ID: #{selectedObject.id}</div>
          </div>

          <CollapsibleCard title="变换" badge="3×3">
            <Vec3Input
              label="位置 (Position)"
              values={position}
              step={0.01}
              onChange={(v) => {
                setPosition(v);
                updateTransform(v, rotation, scale);
              }}
            />
            <Vec3Input
              label="旋转 (Rotation / rad)"
              values={rotation}
              step={0.01}
              onChange={(v) => {
                setRotation(v);
                updateTransform(position, v, scale);
              }}
            />
            <Vec3Input
              label="缩放 (Scale)"
              values={scale}
              step={0.01}
              onChange={(v) => {
                setScale(v);
                updateTransform(position, rotation, v);
              }}
            />
          </CollapsibleCard>

          <CollapsibleCard title="材质">
            <Toggle
              checked={mat?.enabled ?? true}
              onChange={(v) => {
                setMaterial({ ...mat, enabled: v });
                setMaterialDirty(true);
              }}
              label="启用材质"
            />
            <div className="pt-2">
              <div className="flex justify-between items-center mb-1">
                <span className="text-subtext text-xs">基础颜色</span>
                <div className="flex items-center gap-2">
                  <span className="text-[10px] font-mono text-accent">
                    {arrayToHex(mat?.base_color)}
                  </span>
                  <div className="relative">
                    <input
                      type="color"
                      value={arrayToHex(mat?.base_color)}
                      onChange={(e) => {
                        setMaterial({ ...mat, base_color: hexToArray(e.target.value) });
                        setMaterialDirty(true);
                      }}
                      className="w-7 h-7 p-0 border-0 rounded cursor-pointer"
                      style={{ background: 'transparent', padding: 0 }}
                    />
                  </div>
                </div>
              </div>
            </div>
            <Slider
              label="粗糙度 (Roughness)"
              value={mat?.roughness ?? 0.5}
              onChange={(v) => {
                setMaterial({ ...mat, roughness: v });
                setMaterialDirty(true);
              }}
            />
            <Slider
              label="金属度 (Metallic)"
              value={mat?.metallic ?? 0}
              onChange={(v) => {
                setMaterial({ ...mat, metallic: v });
                setMaterialDirty(true);
              }}
            />
            <Slider
              label="高光 (Specular)"
              value={mat?.specular ?? 0.5}
              onChange={(v) => {
                setMaterial({ ...mat, specular: v });
                setMaterialDirty(true);
              }}
            />
            {materialDirty && (
              <div className="text-[10px] text-orange-400 mt-1">材质更新中…</div>
            )}
          </CollapsibleCard>

          <CollapsibleCard title="语义">
            <div className="py-1.5">
              <div className="text-subtext text-xs mb-1">语义标签</div>
              <select
                value={semantic}
                onChange={(e) => updateSemantic(e.target.value)}
              >
                {SEMANTIC_LABELS.map((l) => (
                  <option key={l.value} value={l.value}>{l.label}</option>
                ))}
              </select>
            </div>
          </CollapsibleCard>
        </div>
      </div>
    );
  }

  if (selectedLight) {
    return (
      <div className="flex flex-col min-h-0">
        <div className="panel-title">属性</div>
        <div className="panel-body flex flex-col gap-3 overflow-y-auto">
          <div className="bg-surface/50 rounded px-3 py-2 border border-border">
            <div className="text-subtext text-[10px] uppercase tracking-wider">当前光源</div>
            <div className="text-sm font-semibold">
              {LIGHT_TYPES.find((t) => t.value === selectedLight.type)?.label || selectedLight.type}
            </div>
            <div className="text-[10px] text-subtext font-mono">ID: #{selectedLight.id}</div>
          </div>

          <CollapsibleCard title="变换">
            <Vec3Input
              label="位置 (Position)"
              values={[
                selectedLight.position?.[0] ?? 0,
                selectedLight.position?.[1] ?? 0,
                selectedLight.position?.[2] ?? 0,
              ] as [number, number, number]}
              step={0.1}
              onChange={async (v) => {
                try {
                  await apiFetch(`/api/lights/${selectedLight.id}`, {
                    method: 'PATCH',
                    body: JSON.stringify({ position: v }),
                  });
                  dispatch({ type: 'UPDATE_LIGHT', id: selectedLight.id, patch: { position: v } });
                } catch {}
              }}
            />
          </CollapsibleCard>

          <CollapsibleCard title="光源参数">
            <Slider
              label="强度 (Intensity)"
              value={selectedLight.intensity}
              min={0}
              max={10}
              step={0.1}
              onChange={async (v) => {
                try {
                  await apiFetch(`/api/lights/${selectedLight.id}`, {
                    method: 'PATCH',
                    body: JSON.stringify({ intensity: v }),
                  });
                  dispatch({ type: 'UPDATE_LIGHT', id: selectedLight.id, patch: { intensity: v } });
                } catch {}
              }}
            />
            <Slider
              label="半径 (Radius)"
              value={selectedLight.radius}
              min={0}
              max={10}
              step={0.05}
              onChange={async (v) => {
                try {
                  await apiFetch(`/api/lights/${selectedLight.id}`, {
                    method: 'PATCH',
                    body: JSON.stringify({ radius: v }),
                  });
                  dispatch({ type: 'UPDATE_LIGHT', id: selectedLight.id, patch: { radius: v } });
                } catch {}
              }}
            />
            <div className="pt-2">
              <div className="flex justify-between items-center mb-1">
                <span className="text-subtext text-xs">颜色</span>
                <div className="relative">
                  <input
                    type="color"
                    value={arrayToHex(selectedLight.color)}
                    onChange={async (e) => {
                      const color = hexToArray(e.target.value);
                      try {
                        await apiFetch(`/api/lights/${selectedLight.id}`, {
                          method: 'PATCH',
                          body: JSON.stringify({ color }),
                        });
                        dispatch({ type: 'UPDATE_LIGHT', id: selectedLight.id, patch: { color } });
                      } catch {}
                    }}
                    className="w-7 h-7 p-0 border-0 rounded cursor-pointer"
                    style={{ background: 'transparent' }}
                  />
                </div>
              </div>
            </div>
          </CollapsibleCard>
        </div>
      </div>
    );
  }

  return (
    <div className="flex flex-col min-h-0">
      <div className="panel-title">属性</div>
      <div className="panel-body flex flex-col items-center justify-center flex-1 text-center py-10">
        <div className="text-4xl mb-3 opacity-30">📋</div>
        <div className="text-subtext text-sm">选中物体后编辑属性</div>
        <div className="text-[10px] text-subtext/60 mt-2">
          在左侧物体列表中选择物体<br />或在渲染视图中点击物体
        </div>
      </div>
    </div>
  );
}
