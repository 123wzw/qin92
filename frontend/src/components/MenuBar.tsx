import { useStore, apiFetch } from '@/store';
import { useState } from 'react';
import {
  FileOutlined,
  EditOutlined,
  EyeOutlined,
  PlayCircleOutlined,
  ToolOutlined,
  QuestionCircleOutlined,
  SaveOutlined,
  FolderOpenOutlined,
  PlusOutlined,
  ImportOutlined,
  ExportOutlined,
  UndoOutlined,
  RedoOutlined,
  BulbOutlined,
  ThunderboltOutlined,
  AimOutlined,
  ScissorOutlined,
  InfoCircleOutlined,
} from '@ant-design/icons';

function MenuDropdown({
  label,
  icon,
  children,
}: {
  label: string;
  icon?: React.ReactNode;
  children: React.ReactNode;
}) {
  return (
    <details className="relative group">
      <summary
        className="flex items-center gap-1.5 px-2 py-1 rounded text-sm cursor-pointer list-none hover:bg-border outline-none"
      >
        {icon}
        <span>{label}</span>
      </summary>
      <div
        className="absolute left-0 top-full mt-0.5 bg-surface border border-border rounded-md shadow-xl z-50 py-1 min-w-[180px]"
        onClick={(e) => {
          (e.currentTarget.parentElement as HTMLDetailsElement).open = false;
        }}
      >
        {children}
      </div>
    </details>
  );
}

function MenuItem({
  icon,
  label,
  shortcut,
  onClick,
}: {
  icon?: React.ReactNode;
  label: string;
  shortcut?: string;
  onClick?: () => void;
}) {
  return (
    <button
      onClick={onClick}
      className="w-full flex items-center gap-2 px-3 py-1.5 text-sm hover:bg-border text-left"
    >
      <span className="w-4 text-subtext">{icon}</span>
      <span className="flex-1">{label}</span>
      {shortcut && <span className="text-xs text-subtext">{shortcut}</span>}
    </button>
  );
}

function Separator() {
  return <div className="my-1 border-t border-border" />;
}

export default function MenuBar() {
  const dispatch = useStore(s => s.dispatch);
  const projectName = useStore(s => s.projectName);
  const phase = useStore(s => s.phase);
  const [showAbout, setShowAbout] = useState(false);
  const [showNewProject, setShowNewProject] = useState(false);
  const [newProjectName, setNewProjectName] = useState('');

  const phaseLabels: Record<string, { label: string; color: string }> = {
    idle: { label: '未启动', color: 'bg-gray-500' },
    upload: { label: '上传图像', color: 'bg-blue-500' },
    sfm: { label: 'SfM 重建', color: 'bg-yellow-500' },
    training: { label: '训练中', color: 'bg-accent' },
    editing: { label: '编辑模式', color: 'bg-purple-500' },
  };

  const phaseInfo = phaseLabels[phase] || phaseLabels.idle;

  async function handleSave() {
    try {
      await apiFetch('/api/project/save', { method: 'POST' });
    } catch {}
  }

  async function handleImportImages() {
    const input = document.createElement('input');
    input.type = 'file';
    input.multiple = true;
    input.accept = 'image/*';
    // @ts-ignore
    input.webkitdirectory = true;
    input.onchange = async () => {
      const files = input.files;
      if (!files || files.length === 0) return;
      const fd = new FormData();
      for (let i = 0; i < files.length; i++) fd.append('images', files[i]);
      try {
        await fetch('/api/images/upload', { method: 'POST', body: fd });
        dispatch({ type: 'SET_PHASE', phase: 'sfm' });
      } catch {}
    };
    input.click();
  }

  async function handleExport() {
    try {
      const res = await apiFetch('/api/export/scene', { method: 'POST' });
      const a = document.createElement('a');
      a.href = res.url;
      a.download = res.name || 'scene.glb';
      a.click();
    } catch {}
  }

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

  async function handleRunCOLMAP() {
    try {
      await apiFetch('/api/sfm/run', { method: 'POST' });
      dispatch({ type: 'SET_PHASE', phase: 'sfm' });
    } catch {}
  }

  async function handleRunSAM() {
    try {
      await apiFetch('/api/segmentation/run', { method: 'POST' });
    } catch {}
  }

  async function handleSetResolution(res: string) {
    try {
      await apiFetch('/api/render/resolution', {
        method: 'POST',
        body: JSON.stringify({ resolution: res }),
      });
    } catch {}
  }

  async function handleNewProject() {
    if (!newProjectName.trim()) return;
    try {
      const res = await apiFetch('/api/project/create', {
        method: 'POST',
        body: JSON.stringify({ name: newProjectName.trim() }),
      });
      dispatch({ type: 'SET_PROJECT', dir: res.dir, name: res.name });
      dispatch({ type: 'SET_PHASE', phase: 'upload' });
      setShowNewProject(false);
      setNewProjectName('');
    } catch {}
  }

  function handleOpenProject() {
    const input = document.createElement('input');
    input.type = 'file';
    // @ts-ignore
    input.webkitdirectory = true;
    input.directory = true;
    input.onchange = async () => {
      const files = input.files;
      if (!files || files.length === 0) return;
      const dir = (files[0] as any).webkitRelativePath?.split('/')[0] || files[0].name;
      try {
        const res = await apiFetch('/api/project/open', {
          method: 'POST',
          body: JSON.stringify({ dir }),
        });
        dispatch({ type: 'SET_PROJECT', dir: res.dir, name: res.name });
        dispatch({ type: 'SET_PHASE', phase: res.phase || 'upload' });
      } catch {}
    };
    input.click();
  }

  return (
    <>
      <div className="flex h-10 bg-surface border-b border-border items-center px-3 gap-4 shrink-0">
        <div className="flex items-center gap-0.5">
          <MenuDropdown label="File" icon={<FileOutlined className="text-xs" />}>
            <MenuItem icon={<PlusOutlined />} label="新建项目" shortcut="Ctrl+N" onClick={() => setShowNewProject(true)} />
            <MenuItem icon={<FolderOpenOutlined />} label="打开项目" shortcut="Ctrl+O" onClick={handleOpenProject} />
            <MenuItem icon={<SaveOutlined />} label="保存项目" shortcut="Ctrl+S" onClick={handleSave} />
            <Separator />
            <MenuItem icon={<ImportOutlined />} label="导入图片..." shortcut="Ctrl+I" onClick={handleImportImages} />
            <MenuItem icon={<ExportOutlined />} label="导出场景" shortcut="Ctrl+E" onClick={handleExport} />
          </MenuDropdown>

          <MenuDropdown label="Edit" icon={<EditOutlined className="text-xs" />}>
            <MenuItem icon={<UndoOutlined />} label="撤销" shortcut="Ctrl+Z" onClick={handleUndo} />
            <MenuItem icon={<RedoOutlined />} label="重做" shortcut="Ctrl+Y" onClick={handleRedo} />
          </MenuDropdown>

          <MenuDropdown label="View" icon={<EyeOutlined className="text-xs" />}>
            <MenuItem icon={<PlayCircleOutlined />} label="切换渲染视图" onClick={() => {}} />
            <MenuItem icon={<AimOutlined />} label="切换相机预览" onClick={() => {}} />
            <MenuItem icon={<ThunderboltOutlined />} label="切换对比视图" onClick={() => {}} />
          </MenuDropdown>

          <MenuDropdown label="Render" icon={<PlayCircleOutlined className="text-xs" />}>
            <MenuItem label="分辨率 720p" onClick={() => handleSetResolution('720p')} />
            <MenuItem label="分辨率 1080p" onClick={() => handleSetResolution('1080p')} />
            <MenuItem label="分辨率 4K" onClick={() => handleSetResolution('4K')} />
            <Separator />
            <MenuItem label="帧率 30fps" onClick={() => {}} />
            <MenuItem label="帧率 60fps" onClick={() => {}} />
          </MenuDropdown>

          <MenuDropdown label="Tools" icon={<ToolOutlined className="text-xs" />}>
            <MenuItem icon={<BulbOutlined />} label="运行 COLMAP SfM" onClick={handleRunCOLMAP} />
            <MenuItem icon={<ScissorOutlined />} label="运行 SAM 分割" onClick={handleRunSAM} />
            <Separator />
            <MenuItem icon={<ExportOutlined />} label="导出网格..." onClick={handleExport} />
          </MenuDropdown>

          <MenuDropdown label="Help" icon={<QuestionCircleOutlined className="text-xs" />}>
            <MenuItem icon={<InfoCircleOutlined />} label="关于 NeRStudio" onClick={() => setShowAbout(true)} />
          </MenuDropdown>
        </div>

        <div className="flex-1 flex items-center justify-center gap-3">
          <div className="font-medium text-sm">{projectName || '未命名项目'}</div>
          <div className={`px-2 py-0.5 rounded-full text-xs font-medium text-black ${phaseInfo.color}`}>
            {phaseInfo.label}
          </div>
        </div>

        <div className="flex items-center gap-2">
          <span className="flex items-center gap-1.5 text-xs text-subtext">
            <span className="w-2 h-2 rounded-full bg-green-500 animate-pulse" />
            就绪
          </span>
        </div>
      </div>

      {showNewProject && (
        <div className="fixed inset-0 bg-black/60 backdrop-blur-sm flex items-center justify-center z-50">
          <div className="bg-surface border border-border rounded-xl p-6 w-96 shadow-2xl">
            <h2 className="text-xl font-bold mb-4">创建新项目</h2>
            <label className="block text-sm text-subtext mb-2">项目名称</label>
            <input
              type="text"
              value={newProjectName}
              onChange={(e) => setNewProjectName(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && handleNewProject()}
              placeholder="项目名"
              autoFocus
            />
            <div className="flex justify-end gap-2 mt-4">
              <button
                onClick={() => {
                  setShowNewProject(false);
                  setNewProjectName('');
                }}
                className="btn btn-ghost"
              >
                取消
              </button>
              <button onClick={handleNewProject} className="btn btn-primary">
                创建
              </button>
            </div>
          </div>
        </div>
      )}

      {showAbout && (
        <div className="fixed inset-0 bg-black/60 backdrop-blur-sm flex items-center justify-center z-50">
          <div className="bg-surface border border-border rounded-xl p-6 w-96 shadow-2xl">
            <h2 className="text-xl font-bold mb-2">关于 NeRStudio</h2>
            <p className="text-sm text-subtext mb-4">
              基于 Instant-NGP 的 3D 场景重建与实时编辑系统
            </p>
            <p className="text-sm text-subtext mb-1">版本：1.0.0</p>
            <p className="text-sm text-subtext mb-4">© 2024 NeRStudio Team</p>
            <div className="flex justify-end">
              <button onClick={() => setShowAbout(false)} className="btn btn-primary">
                关闭
              </button>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
