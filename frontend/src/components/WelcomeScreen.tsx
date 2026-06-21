import { useState, useRef } from 'react';
import { useStore, apiFetch } from '@/store';
import {
  CameraOutlined,
  ThunderboltOutlined,
  FormatPainterOutlined,
  BulbOutlined,
  FolderOpenOutlined,
  PlusOutlined,
  CheckCircleOutlined,
} from '@ant-design/icons';

export default function WelcomeScreen() {
  const dispatch = useStore(s => s.dispatch);
  const [showCreateModal, setShowCreateModal] = useState(false);
  const [projectName, setProjectName] = useState('');
  const [error, setError] = useState('');
  const [creating, setCreating] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  async function handleCreateProject() {
    if (!projectName.trim()) {
      setError('请输入项目名称');
      return;
    }
    setError('');
    setCreating(true);
    try {
      const res = await apiFetch('/api/project/create', {
        method: 'POST',
        body: JSON.stringify({ name: projectName.trim() }),
      });
      dispatch({ type: 'SET_PROJECT', dir: res.dir, name: res.name });
      dispatch({ type: 'SET_PHASE', phase: 'upload' });
    } catch (e: any) {
      setError(e.message || '创建失败');
    } finally {
      setCreating(false);
    }
  }

  function handleOpenProject() {
    fileInputRef.current?.click();
  }

  async function handleFileSelect(e: React.ChangeEvent<HTMLInputElement>) {
    const files = e.target.files;
    if (!files || files.length === 0) return;
    const dir = (files[0] as any).webkitRelativePath?.split('/')[0] || files[0].name;
    try {
      const res = await apiFetch('/api/project/open', {
        method: 'POST',
        body: JSON.stringify({ dir: dir }),
      });
      dispatch({ type: 'SET_PROJECT', dir: res.dir, name: res.name });
      dispatch({ type: 'SET_PHASE', phase: res.phase || 'upload' });
    } catch {}
  }

  const features = [
    { icon: <CameraOutlined />, title: '照片转 3D', desc: '多视角图像一键重建 3D 场景', color: 'from-blue-500 to-cyan-500' },
    { icon: <ThunderboltOutlined />, title: '实时渲染', desc: '30fps@1080p 低延迟实时渲染', color: 'from-yellow-500 to-orange-500' },
    { icon: <FormatPainterOutlined />, title: '交互式物体编辑', desc: '选择、移动、旋转、缩放物体', color: 'from-purple-500 to-pink-500' },
    { icon: <BulbOutlined />, title: '动态光照模拟', desc: '实时调整光照参数与效果', color: 'from-green-500 to-emerald-500' },
  ];

  return (
    <div className="flex flex-col items-center justify-center min-h-full bg-gradient-to-br from-panel via-surface to-panel px-6">
      <div className="absolute inset-0 overflow-hidden pointer-events-none">
        <div className="absolute -top-40 -right-40 w-96 h-96 bg-accent/10 rounded-full blur-3xl" />
        <div className="absolute -bottom-40 -left-40 w-96 h-96 bg-accent2/10 rounded-full blur-3xl" />
      </div>

      <div className="relative z-10 flex flex-col items-center max-w-4xl w-full">
        <div className="mb-4 text-7xl mb-2" />
        <h1 className="text-6xl font-bold text-transparent bg-clip-text bg-gradient-to-r from-accent via-blue-400 to-accent2 mb-4 tracking-tight">
          NeRStudio
        </h1>
        <p className="text-xl text-subtext mb-12 text-center">
          基于 Instant-NGP 的 3D 场景重建与实时编辑系统
        </p>

        <div className="flex gap-4 mb-16">
          <button
            onClick={() => setShowCreateModal(true)}
            className="group relative px-8 py-4 rounded-lg bg-gradient-to-r from-accent to-blue-500 text-black font-semibold text-base
                       hover:shadow-lg hover:shadow-accent/30 transition-all duration-200 flex items-center gap-2"
          >
            <PlusOutlined />
            创建新项目
          </button>
          <button
            onClick={handleOpenProject}
            className="px-8 py-4 rounded-lg bg-surface border border-border text-text font-semibold text-base
                       hover:bg-border transition-all duration-200 flex items-center gap-2"
          >
            <FolderOpenOutlined />
            打开已有项目
          </button>
          <input
            ref={fileInputRef}
            type="file"
            className="hidden"
            // @ts-ignore
            webkitdirectory=""
            directory=""
            onChange={handleFileSelect}
          />
        </div>

        <div className="grid grid-cols-2 md:grid-cols-4 gap-4 w-full mb-16">
          {features.map((f, i) => (
            <div
              key={i}
              className="bg-surface/60 backdrop-blur-sm border border-border rounded-xl p-5 flex flex-col items-center text-center
                         hover:border-accent/50 hover:bg-surface transition-all duration-200"
            >
              <div className={`w-12 h-12 rounded-lg bg-gradient-to-br ${f.color} flex items-center justify-center text-white text-xl mb-3`}>
                {f.icon}
              </div>
              <div className="font-semibold mb-1">{f.title}</div>
              <div className="text-xs text-subtext">{f.desc}</div>
            </div>
          ))}
        </div>

        <div className="flex items-center gap-2 text-sm text-subtext">
          <CheckCircleOutlined className="text-green-500" />
          <span>系统要求：NVIDIA GPU (RTX 2060+) · 16GB RAM · Windows 10/11 或 Ubuntu 20.04+ · CUDA 11.8+ · Python 3.10+
        </div>
      </div>

      {showCreateModal && (
        <div className="fixed inset-0 bg-black/60 backdrop-blur-sm flex items-center justify-center z-50">
          <div className="bg-surface border border-border rounded-xl p-6 w-96 shadow-2xl">
          <h2 className="text-xl font-bold mb-4">创建新项目</h2>
          <label className="block text-sm text-subtext mb-2">项目名称</label>
          <input
            type="text"
            value={projectName}
            onChange={(e) => setProjectName(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && handleCreateProject()}
            placeholder="例如：my_scene"
            className="mb-2"
            autoFocus
          />
          {error && <div className="text-red-400 text-sm mb-3">{error}</div>}
          <div className="flex justify-end gap-2 mt-4">
            <button
              onClick={() => {
                setShowCreateModal(false);
                setError('');
                setProjectName('');
              }}
              className="btn btn-ghost"
            >
              取消
            </button>
            <button
              onClick={handleCreateProject}
              disabled={creating}
              className="btn btn-primary"
            >
              {creating ? '创建中...' : '创建'}
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
