import React, { useState, useMemo, useEffect } from 'react';
import {
  Folder,
  FolderOpen,
  FileCode,
  FileText,
  Copy,
  Check,
  Download,
  GitBranch,
  Terminal,
  ChevronRight,
  ChevronDown,
  Search,
  Layers,
  X,
  Zap,
  Plus,
  Minus,
  BookOpen,
  Play,
  UploadCloud,
  ExternalLink,
  AlertCircle,
  Loader2,
  FolderGit2
} from 'lucide-react';
import { FlagshipProject } from '../types';
import {
  RepoFile,
  buildRepoFiles,
  downloadProjectGitZip,
  downloadProjectNotebook,
  buildColabNotebookCells,
  buildColabPercentScript,
  buildMonorepoBundle,
  generateGitPushCommands
} from '../utils/repoBuilder';

interface CodeRepoStructureTabProps {
  flagshipProjects: FlagshipProject[];
  datacampProjects: FlagshipProject[];
  initialProjectId?: string;
  initialOpenPushToken?: number;
}

// VS Code style syntax highlighter helper
function highlightCodeToJSX(code: string) {
  const lines = code.split('\n');
  return lines.map((line, lineIdx) => {
    if (line.trim().startsWith('#') || line.trim().startsWith('//')) {
      return (
        <div key={lineIdx} className="flex items-start hover:bg-slate-400/20">
          <span className="select-none text-right pr-4 text-slate-500 font-mono text-[10px] w-8 shrink-0 opacity-70">
            {lineIdx + 1}
          </span>
          <div className="whitespace-pre text-slate-600 italic flex-1 min-w-0">
            {line || ' '}
          </div>
        </div>
      );
    }

    const regex = /(\b(?:import|from|def|class|return|pub|fn|struct|impl|use|if|else|for|in|self|super|let|mut|async|await|const|var|pub|crate|mod)\b|\b(?:Tensor|Module|HashMap|String|Result|Option|Self|Vec|f32|u64|u32|int|float|str|bool|torch|nn|F|rayon)\b|"[^"]*"|'[^']*'|\b\d+(?:\.\d+)?\b|#.*|\/\/.*)/g;

    const parts: React.ReactNode[] = [];
    let lastIndex = 0;
    let match;

    while ((match = regex.exec(line)) !== null) {
      if (match.index > lastIndex) {
        parts.push(line.substring(lastIndex, match.index));
      }

      const matchedText = match[0];

      if (matchedText.startsWith('#') || matchedText.startsWith('//')) {
        parts.push(<span key={match.index} className="text-slate-600 italic">{matchedText}</span>);
      } else if (matchedText.startsWith('"') || matchedText.startsWith("'")) {
        parts.push(<span key={match.index} className="text-emerald-800 font-medium">{matchedText}</span>);
      } else if (!isNaN(Number(matchedText))) {
        parts.push(<span key={match.index} className="text-amber-800 font-medium">{matchedText}</span>);
      } else if (/^(?:Tensor|Module|HashMap|String|Result|Option|Self|Vec|f32|u64|u32|int|float|str|bool|torch|nn|F|rayon)$/.test(matchedText)) {
        parts.push(<span key={match.index} className="text-sky-800 font-semibold">{matchedText}</span>);
      } else {
        parts.push(<span key={match.index} className="text-indigo-800 font-semibold">{matchedText}</span>);
      }

      lastIndex = regex.lastIndex;
    }

    if (lastIndex < line.length) {
      parts.push(line.substring(lastIndex));
    }

    return (
      <div key={lineIdx} className="flex items-start hover:bg-slate-400/20">
        <span className="select-none text-right pr-4 text-slate-500 font-mono text-[10px] w-8 shrink-0 opacity-70">
          {lineIdx + 1}
        </span>
        <div className="whitespace-pre flex-1 min-w-0">
          {parts.length > 0 ? parts : (line || ' ')}
        </div>
      </div>
    );
  });
}

export default function CodeRepoStructureTab({
  flagshipProjects,
  datacampProjects,
  initialProjectId,
  initialOpenPushToken
}: CodeRepoStructureTabProps) {
  const allProjects = useMemo(
    () => [...flagshipProjects, ...datacampProjects],
    [flagshipProjects, datacampProjects]
  );

  const [selectedProjectId, setSelectedProjectId] = useState<string>(
    initialProjectId || allProjects[0]?.id || ''
  );
  const [searchTerm, setSearchTerm] = useState('');
  const [expandedFolders, setExpandedFolders] = useState<Record<string, boolean>>({
    docs: true,
    metadata: true,
    notebooks: true,
    github: true,
    vscode: true,
    devcontainer: true,
    configs: true,
    src: true,
    tests: true,
    root: true
  });
  const [selectedFilePath, setSelectedFilePath] = useState<string>(
    `notebooks/${(initialProjectId || allProjects[0]?.id || '')}_colab.ipynb`
  );
  const [notebookViewMode, setNotebookViewMode] = useState<'cells' | 'json'>('cells');
  const [leftSidebarTab, setLeftSidebarTab] = useState<'tree' | 'topology'>('tree');
  const [copiedCellId, setCopiedCellId] = useState<string | null>(null);
  const [copiedFile, setCopiedFile] = useState(false);
  const [copiedBundle, setCopiedBundle] = useState(false);
  const [copiedGitScript, setCopiedGitScript] = useState(false);
  const [isDownloadingZip, setIsDownloadingZip] = useState(false);
  const [showGitModal, setShowGitModal] = useState(false);
  const [showPushGitModal, setShowPushGitModal] = useState(false);
  const [gitStatus, setGitStatus] = useState<{
    githubConfigured: boolean;
    defaultOwner: string;
    defaultRepo: string;
    defaultBranch: string;
  } | null>(null);
  const [pushMode, setPushMode] = useState<'directory_in_repo' | 'separate_project_repo'>('directory_in_repo');
  const [gitOwner, setGitOwner] = useState('');
  const [gitRepo, setGitRepo] = useState('ai-ml-research-portfolio');
  const [gitBranch, setGitBranch] = useState('main');
  const [gitPrivate, setGitPrivate] = useState(false);
  const [gitCommitMsg, setGitCommitMsg] = useState('');
  const [isPushingGit, setIsPushingGit] = useState(false);
  const [pushError, setPushError] = useState<string | null>(null);
  const [pushResult, setPushResult] = useState<{
    owner: string;
    repo: string;
    branch: string;
    directoryName: string;
    directoryUrl: string;
    repoUrl: string;
    commitSha: string;
    commitUrl: string;
    filesCommitted: number;
    createdRepository: boolean;
  } | null>(null);
  const [pushedHistory, setPushedHistory] = useState<
    Array<{
      projectId: string;
      repo: string;
      directoryUrl: string;
      filesCommitted: number;
      timestamp: string;
    }>
  >([]);
  // Default font size reduced by 3 points (12px) with +/- adjusters
  const [codeFontSize, setCodeFontSize] = useState<number>(12);
  const [editorMode, setEditorMode] = useState<'RO' | 'RW'>('RO');
  const [fileEdits, setFileEdits] = useState<Record<string, string>>(() => {
    try {
      const saved = localStorage.getItem('ml_studio_file_edits_v1');
      if (saved) return JSON.parse(saved);
    } catch {
      // ignore
    }
    return {};
  });
  const [lastSavedTimestamp, setLastSavedTimestamp] = useState<Date | null>(null);
  const [autoSaveStatus, setAutoSaveStatus] = useState<string | null>(null);

  const activeProject = useMemo(() => {
    return allProjects.find((p) => p.id === selectedProjectId) || allProjects[0];
  }, [allProjects, selectedProjectId]);

  const repoFiles = useMemo(() => {
    if (!activeProject) return [];
    const base = buildRepoFiles(activeProject);
    return base.map((file) => {
      const key = `${activeProject.id}:${file.path}`;
      return fileEdits[key] !== undefined
        ? { ...file, content: fileEdits[key] }
        : file;
    });
  }, [activeProject, fileEdits]);

  const activeFile = useMemo(() => {
    return repoFiles.find((f) => f.path === selectedFilePath) || repoFiles[0];
  }, [repoFiles, selectedFilePath]);

  const activeFileKey = activeProject && activeFile ? `${activeProject.id}:${activeFile.path}` : '';
  const currentFileContent = activeFile ? (fileEdits[activeFileKey] ?? activeFile.content) : '';
  const isFileModified = activeFileKey ? fileEdits[activeFileKey] !== undefined : false;

  const handleSaveCode = () => {
    if (!activeFileKey) return;
    try {
      const savedMap = JSON.parse(localStorage.getItem('ml_studio_file_edits_v1') || '{}');
      savedMap[activeFileKey] = currentFileContent;
      localStorage.setItem('ml_studio_file_edits_v1', JSON.stringify(savedMap));
    } catch {
      // ignore
    }
    setLastSavedTimestamp(new Date());
    setAutoSaveStatus('Code saved successfully!');
    setTimeout(() => setAutoSaveStatus(null), 3000);
  };

  useEffect(() => {
    const timer = setInterval(() => {
      if (editorMode === 'RW' && activeFileKey) {
        try {
          const savedMap = JSON.parse(localStorage.getItem('ml_studio_file_edits_v1') || '{}');
          if (fileEdits[activeFileKey] !== undefined) {
            savedMap[activeFileKey] = fileEdits[activeFileKey];
            localStorage.setItem('ml_studio_file_edits_v1', JSON.stringify(savedMap));
            setLastSavedTimestamp(new Date());
            setAutoSaveStatus('Auto-saved (every 2 mins)');
            setTimeout(() => setAutoSaveStatus(null), 3000);
          }
        } catch {
          // ignore
        }
      }
    }, 120000); // 2 minutes

    return () => clearInterval(timer);
  }, [editorMode, activeFileKey, fileEdits]);

  useEffect(() => {
    if (initialProjectId) {
      setSelectedProjectId(initialProjectId);
      setSelectedFilePath(`notebooks/${initialProjectId}_colab.ipynb`);
    }
  }, [initialProjectId]);

  useEffect(() => {
    if (initialOpenPushToken && initialOpenPushToken > 0) {
      const targetProj = initialProjectId
        ? allProjects.find((p) => p.id === initialProjectId) || activeProject
        : activeProject;
      handleOpenPushModal(targetProj);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [initialOpenPushToken, initialProjectId]);

  const filteredProjects = useMemo(() => {
    if (!searchTerm.trim()) return allProjects;
    const q = searchTerm.toLowerCase();
    return allProjects.filter(
      (p) =>
        p.title.toLowerCase().includes(q) ||
        p.domain.toLowerCase().includes(q) ||
        p.techStack.some((t) => t.toLowerCase().includes(q))
    );
  }, [allProjects, searchTerm]);



  const notebookCells = useMemo(() => {
    return activeProject ? buildColabNotebookCells(activeProject) : [];
  }, [activeProject]);

  const folders = useMemo(() => {
    return {
      docs: repoFiles.filter((f) => f.folder === 'docs'),
      metadata: repoFiles.filter((f) => f.folder === 'metadata'),
      notebooks: repoFiles.filter((f) => f.folder === 'notebooks'),
      github: repoFiles.filter((f) => f.folder === '.github' || f.path.startsWith('.github/')),
      vscode: repoFiles.filter((f) => f.folder === '.vscode' || f.path.startsWith('.vscode/')),
      devcontainer: repoFiles.filter((f) => f.folder === '.devcontainer' || f.path.startsWith('.devcontainer/')),
      configs: repoFiles.filter((f) => f.folder === 'configs'),
      src: repoFiles.filter((f) => f.folder === 'src'),
      tests: repoFiles.filter((f) => f.folder === 'tests'),
      root: repoFiles.filter((f) => f.folder === 'root')
    };
  }, [repoFiles]);

  const toggleFolder = (name: string) => {
    setExpandedFolders((prev) => ({ ...prev, [name]: !prev[name] }));
  };

  const handleSelectProject = (id: string) => {
    setSelectedProjectId(id);
    setSelectedFilePath(`notebooks/${id}_colab.ipynb`);
  };

  const handleCopyCell = (cellId: string, text: string) => {
    navigator.clipboard.writeText(text);
    setCopiedCellId(cellId);
    setTimeout(() => setCopiedCellId(null), 1800);
  };

  const handleCopyFile = () => {
    if (!activeFile) return;
    navigator.clipboard.writeText(activeFile.content);
    setCopiedFile(true);
    setTimeout(() => setCopiedFile(false), 2000);
  };

  const handleCopyBundle = () => {
    if (!activeProject) return;
    navigator.clipboard.writeText(buildMonorepoBundle(activeProject));
    setCopiedBundle(true);
    setTimeout(() => setCopiedBundle(false), 2200);
  };

  const handleCopyGitScript = () => {
    if (!activeProject) return;
    navigator.clipboard.writeText(generateGitPushCommands(activeProject));
    setCopiedGitScript(true);
    setTimeout(() => setCopiedGitScript(false), 2200);
  };

  const handleDownloadZip = async () => {
    if (!activeProject) return;
    setIsDownloadingZip(true);
    try {
      await downloadProjectGitZip(activeProject);
    } catch (err) {
      console.error('Failed to create Git zip package:', err);
    } finally {
      setIsDownloadingZip(false);
    }
  };

  const handleOpenPushModal = async (targetOverride?: FlagshipProject) => {
    const target = targetOverride || activeProject;
    if (!target) return;
    setPushError(null);
    setPushResult(null);
    setGitCommitMsg(
      `feat(${target.id}): push ${target.title} directory (docs, code & details)`
    );
    setShowPushGitModal(true);

    try {
      const res = await fetch('/api/git/status');
      const contentType = res.headers.get('content-type') || '';
      if (res.ok && contentType.includes('application/json')) {
        const status = await res.json();
        setGitStatus(status);
        if (status.defaultOwner && !gitOwner) setGitOwner(status.defaultOwner);
        if (status.defaultBranch) setGitBranch(status.defaultBranch);
        if (pushMode === 'directory_in_repo' && status.defaultRepo) {
          setGitRepo(status.defaultRepo);
        } else if (pushMode === 'separate_project_repo') {
          setGitRepo(target.id);
        }
      }
    } catch {
      // Status check optional; UI remains usable with directory ZIP fallback
    }
  };

  const handleModeChange = (nextMode: 'directory_in_repo' | 'separate_project_repo') => {
    setPushMode(nextMode);
    if (!activeProject) return;
    if (nextMode === 'separate_project_repo') {
      setGitRepo(activeProject.id);
    } else {
      setGitRepo(gitStatus?.defaultRepo || 'ai-ml-research-portfolio');
    }
  };

  const handlePushToGit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeProject) return;
    setIsPushingGit(true);
    setPushError(null);
    setPushResult(null);

    try {
      const res = await fetch('/api/git/push-project', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          projectId: activeProject.id,
          projectTitle: activeProject.title,
          mode: pushMode,
          owner: gitOwner.trim() || undefined,
          repo: gitRepo.trim() || (pushMode === 'separate_project_repo' ? activeProject.id : 'ai-ml-research-portfolio'),
          branch: gitBranch.trim() || 'main',
          commitMessage: gitCommitMsg.trim() || undefined,
          isPrivate: gitPrivate,
          createRepoIfMissing: true,
          files: repoFiles.map((f) => ({ path: f.path, content: f.content })),
        }),
      });

      const contentType = res.headers.get('content-type') || '';
      if (!contentType.includes('application/json')) {
        throw new Error(
          'Backend Git API is unavailable in static GitHub Pages hosting. Use Download Directory (.zip) or Copy Push Commands instead.'
        );
      }

      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || 'Failed to push project directory to Git.');
      }

      setPushResult(data);
      setPushedHistory((prev) => [
        {
          projectId: data.directoryName,
          repo: `${data.owner}/${data.repo}`,
          directoryUrl: data.directoryUrl,
          filesCommitted: data.filesCommitted,
          timestamp: new Date().toLocaleTimeString(),
        },
        ...prev.filter((item) => !(item.projectId === data.directoryName && item.repo === `${data.owner}/${data.repo}`)),
      ]);
    } catch (err: any) {
      setPushError(err?.message || 'Unable to push project directory to Git.');
    } finally {
      setIsPushingGit(false);
    }
  };

  const asciiTree = useMemo(() => {
    if (!activeProject) return '';
    return [
      `${activeProject.id}/`,
      `├── docs/`,
      ...folders.docs.map((f, i) => `│   ${i === folders.docs.length - 1 ? '└──' : '├──'} ${f.name}`),
      `├── metadata/`,
      ...folders.metadata.map((f, i) => `│   ${i === folders.metadata.length - 1 ? '└──' : '├──'} ${f.name}`),
      `├── notebooks/`,
      ...folders.notebooks.map((f, i) => `│   ${i === folders.notebooks.length - 1 ? '└──' : '├──'} ${f.name}`),
      `├── .github/workflows/`,
      ...folders.github.map((f, i) => `│   ${i === folders.github.length - 1 ? '└──' : '├──'} ${f.name}`),
      `├── .vscode/`,
      ...folders.vscode.map((f, i) => `│   ${i === folders.vscode.length - 1 ? '└──' : '├──'} ${f.name}`),
      `├── .devcontainer/`,
      ...folders.devcontainer.map((f, i) => `│   ${i === folders.devcontainer.length - 1 ? '└──' : '├──'} ${f.name}`),
      `├── configs/`,
      ...folders.configs.map((f, i) => `│   ${i === folders.configs.length - 1 ? '└──' : '├──'} ${f.name}`),
      `├── src/`,
      ...folders.src.map((f, i) => `│   ${i === folders.src.length - 1 ? '└──' : '├──'} ${f.name}`),
      `├── tests/`,
      ...folders.tests.map((f, i) => `│   ${i === folders.tests.length - 1 ? '└──' : '├──'} ${f.name}`),
      ...folders.root.map((f, i) => `${i === folders.root.length - 1 ? '└──' : '├──'} ${f.name}`)
    ].join('\n');
  }, [activeProject, folders]);

  if (!activeProject) return null;

  return (
    <div className="space-y-4">
      {/* Header Banner */}
      <div className="bg-slate-100 hover:bg-slate-200/80 p-4 rounded-xl border border-slate-300 shadow-2xs transition-all duration-200">
        <div className="flex flex-col gap-4">
          <div className="space-y-1.5">
            <h2 className="text-2xl font-bold text-slate-900 tracking-tight">
              Code Repository &amp; Colab / Jupyter Notebook Studio
            </h2>
            <p className="text-slate-700 text-sm max-w-4xl leading-relaxed">
              Every project is <strong>GitHub Executable</strong> with automated CI (<code className="font-mono text-blue-900 font-semibold">workflow_dispatch</code> for 1-click cloud execution), pre-configured for <strong>VS Code &amp; Codespaces</strong> (F5 launch configs, tasks, Dev Containers), and includes an executable <code className="font-mono text-amber-900 font-semibold">.ipynb</code> notebook for Google Colab &amp; Jupyter.
            </p>
          </div>

          {/* Action Toolbar (Last Line - Compact Size) */}
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              onClick={() => handleOpenPushModal()}
              className="px-2.5 py-1 bg-slate-700 hover:bg-slate-600 text-white rounded-md text-[10px] font-semibold flex items-center gap-1 transition-colors shadow-xs cursor-pointer"
              title="Push this project's documentation, code, and details as a dedicated directory in Git"
            >
              <UploadCloud className="w-3 h-3 text-slate-200" />
              <span>Push to Git ({activeProject.id}/)</span>
            </button>

            <button
              onClick={() => downloadProjectNotebook(activeProject)}
              className="px-2 py-1 bg-slate-100 hover:bg-slate-200 text-slate-800 border border-slate-300 rounded-md text-[10px] font-semibold flex items-center gap-1 transition-colors shadow-xs cursor-pointer"
              title="Download .ipynb notebook ready to upload directly to Google Colab or Jupyter"
            >
              <BookOpen className="w-3 h-3 text-slate-600" />
              <span>Download .ipynb (Colab / Jupyter)</span>
            </button>

            <button
              onClick={handleDownloadZip}
              disabled={isDownloadingZip}
              className="px-2 py-1 bg-slate-100 hover:bg-slate-200 disabled:opacity-60 text-slate-800 border border-slate-300 rounded-md text-[10px] font-semibold flex items-center gap-1 transition-colors shadow-xs cursor-pointer"
            >
              <Download className="w-3 h-3 text-slate-600" />
              <span>{isDownloadingZip ? 'Packaging ZIP...' : 'Download Directory (.zip)'}</span>
            </button>

            <button
              onClick={() => setSelectedFilePath('.vscode/launch.json')}
              className="px-2 py-1 bg-slate-100 hover:bg-slate-200 text-slate-800 border border-slate-300 rounded-md text-[10px] font-semibold flex items-center gap-1 transition-colors shadow-xs cursor-pointer"
              title="View VS Code F5 debugger and launch configurations"
            >
              <Terminal className="w-3 h-3 text-slate-600" />
              <span>VS Code (F5 Launch &amp; Tasks)</span>
            </button>

            <button
              onClick={() => setShowGitModal(true)}
              className="px-2 py-1 bg-slate-100 hover:bg-slate-200 text-slate-800 border border-slate-300 rounded-md text-[10px] font-semibold flex items-center gap-1 transition-colors shadow-xs cursor-pointer"
            >
              <GitBranch className="w-3 h-3 text-slate-600" />
              <span>VS Code &amp; GitHub Guide</span>
            </button>

            <button
              onClick={handleCopyGitScript}
              className="px-2 py-1 bg-slate-200 hover:bg-slate-300 text-slate-900 border border-slate-300 rounded-md text-[10px] font-semibold flex items-center gap-1 transition-colors shadow-xs cursor-pointer"
            >
              {copiedGitScript ? (
                <>
                  <Check className="w-3 h-3 text-emerald-700" />
                  <span className="text-emerald-800 font-bold">Copied CLI!</span>
                </>
              ) : (
                <>
                  <Terminal className="w-3 h-3 text-slate-600" />
                  <span>Copy Push Commands</span>
                </>
              )}
            </button>

            <button
              onClick={handleCopyBundle}
              className="px-2 py-1 bg-slate-200 hover:bg-slate-300 text-slate-800 border border-slate-300 rounded-md text-[10px] font-semibold flex items-center gap-1 transition-colors shadow-xs cursor-pointer"
              title="Copy full Colab/Jupyter cell-delimited (# %%) monorepo bundle"
            >
              {copiedBundle ? (
                <>
                  <Check className="w-3 h-3 text-emerald-700" />
                  <span className="text-emerald-800 font-bold">Copied!</span>
                </>
              ) : (
                <>
                  <Copy className="w-3 h-3" />
                  <span>Copy Bundle</span>
                </>
              )}
            </button>
          </div>
        </div>

        {/* Project Repository Selector */}
        <div className="mt-6 pt-5 border-t border-slate-300 flex flex-col md:flex-row gap-4 items-stretch md:items-center justify-between">
          <div className="flex-1 flex flex-col sm:flex-row sm:items-center gap-3">
            <span className="text-xs font-semibold text-slate-800 flex items-center gap-1.5 shrink-0">
              <GitBranch className="w-4 h-4 text-blue-900" />
              <span>Active Repository ({allProjects.length} Total):</span>
            </span>
            <select
              value={activeProject.id}
              onChange={(e) => handleSelectProject(e.target.value)}
              className="flex-1 bg-white border border-slate-300 rounded-xl px-4 py-2 text-xs font-semibold text-slate-900 focus:outline-none focus:border-blue-900 shadow-xs"
            >
              <optgroup label={`Storyboard — Starred (${flagshipProjects.length})`}>
                {flagshipProjects
                  .filter((p) => filteredProjects.includes(p))
                  .map((p) => (
                    <option key={p.id} value={p.id}>
                      ★ [{p.difficulty}] {p.title}
                    </option>
                  ))}
              </optgroup>
              <optgroup label={`ML Case Studies Catalog (${datacampProjects.length} Unpinned · ${allProjects.length} Total)`}>
                {datacampProjects
                  .filter((p) => filteredProjects.includes(p))
                  .map((p) => (
                    <option key={p.id} value={p.id}>
                      [{p.difficulty}] {p.title}
                    </option>
                  ))}
              </optgroup>
            </select>
          </div>

          <div className="relative w-full md:w-64">
            <Search className="w-4 h-4 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              placeholder="Filter repositories..."
              className="w-full bg-white border border-slate-300 rounded-xl pl-9 pr-4 py-2 text-xs text-slate-900 placeholder:text-slate-500 focus:outline-none focus:border-blue-900 shadow-xs"
            />
          </div>
        </div>
      </div>

      {/* Interactive Repository Explorer + File Content Viewer */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Sidebar: Interactive Directory Structure + Repository Topology Tabs */}
        <div className="lg:col-span-4 space-y-4">
          <div className="bg-slate-100 border border-slate-300 rounded-2xl p-3.5 shadow-xs space-y-3">
            {/* Sidebar Mode Tabs */}
            <div className="grid grid-cols-2 gap-1 bg-slate-200/80 p-1 rounded-xl border border-slate-300">
              <button
                type="button"
                onClick={() => setLeftSidebarTab('tree')}
                className={`px-2.5 py-1.5 rounded-lg text-[11px] font-semibold flex items-center justify-center gap-1.5 transition-colors cursor-pointer ${
                  leftSidebarTab === 'tree'
                    ? 'bg-white text-blue-900 shadow-2xs border border-slate-300'
                    : 'text-slate-700 hover:text-slate-900'
                }`}
              >
                <FolderOpen className="w-3.5 h-3.5 shrink-0" />
                <span>Directory ({repoFiles.length})</span>
              </button>
              <button
                type="button"
                onClick={() => setLeftSidebarTab('topology')}
                className={`px-2.5 py-1.5 rounded-lg text-[11px] font-semibold flex items-center justify-center gap-1.5 transition-colors cursor-pointer ${
                  leftSidebarTab === 'topology'
                    ? 'bg-white text-rose-900 shadow-2xs border border-slate-300'
                    : 'text-slate-700 hover:text-slate-900'
                }`}
              >
                <Layers className="w-3.5 h-3.5 shrink-0" />
                <span>Topology (ASCII Map)</span>
              </button>
            </div>

            {leftSidebarTab === 'tree' ? (
              <div>
                <div className="flex items-center justify-between pb-2 mb-2 border-b border-slate-300">
                  <div className="flex items-center gap-1.5 text-xs font-mono font-bold text-slate-900 truncate">
                    <FolderOpen className="w-3.5 h-3.5 text-blue-900 shrink-0" />
                    <span className="truncate">{activeProject.id}/</span>
                  </div>
                  <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-emerald-100 text-emerald-900 border border-emerald-300 font-bold shrink-0">
                    {repoFiles.length} Files
                  </span>
                </div>

                <div className="space-y-0.5 text-xs font-mono">
                  {(['docs', 'metadata', 'notebooks', 'github', 'vscode', 'devcontainer', 'configs', 'src', 'tests'] as const).map((folderKey) => {
                    const displayName =
                      folderKey === 'github'
                        ? '.github/workflows/'
                        : folderKey === 'vscode'
                          ? '.vscode/'
                          : folderKey === 'devcontainer'
                            ? '.devcontainer/'
                            : `${folderKey}/`;
                    const folderFiles = folders[folderKey];
                    if (!folderFiles || folderFiles.length === 0) return null;

                    return (
                      <div key={folderKey} className="space-y-0.5">
                        <button
                          onClick={() => toggleFolder(folderKey)}
                          className="w-full flex items-center gap-1.5 px-1.5 py-1 rounded-md text-slate-800 hover:bg-slate-200 font-semibold transition-colors text-left"
                        >
                          {expandedFolders[folderKey] ? (
                            <ChevronDown className="w-3 h-3 text-slate-500 shrink-0" />
                          ) : (
                            <ChevronRight className="w-3 h-3 text-slate-500 shrink-0" />
                          )}
                          {expandedFolders[folderKey] ? (
                            <FolderOpen className="w-3.5 h-3.5 text-blue-900 shrink-0" />
                          ) : (
                            <Folder className="w-3.5 h-3.5 text-blue-900 shrink-0" />
                          )}
                          <span className="truncate">{displayName}</span>
                        </button>

                        {expandedFolders[folderKey] && (
                          <div className="pl-3 space-y-0.5 border-l border-slate-300 ml-2 my-0.5">
                            {folderFiles.map((file, fIdx) => {
                              const isSelected = activeFile?.path === file.path;
                              const isLast = fIdx === folderFiles.length - 1;
                              return (
                                <button
                                  key={file.path}
                                  onClick={() => setSelectedFilePath(file.path)}
                                  className={`w-full flex items-center gap-1.5 px-2 py-1 rounded-md text-left transition-colors ${
                                    isSelected
                                      ? 'bg-slate-700 text-white font-bold shadow-xs'
                                      : 'text-slate-700 hover:bg-slate-200'
                                  }`}
                                >
                                  <span className="text-slate-400 font-mono select-none text-[11px]">
                                    {isLast ? '└──' : '├──'}
                                  </span>
                                  <FileCode
                                    className={`w-3 h-3 shrink-0 ${
                                      isSelected ? 'text-white' : 'text-slate-600'
                                    }`}
                                  />
                                  <span className="truncate">{file.name}</span>
                                </button>
                              );
                            })}
                          </div>
                        )}
                      </div>
                    );
                  })}

                  {/* Root Directory Files */}
                  <div className="pt-2 mt-2 border-t border-slate-300 space-y-0.5">
                    <span className="text-[10px] uppercase font-bold text-slate-500 px-1.5 block mb-1">
                      Root Files ({folders.root.length})
                    </span>
                    <div className="pl-1.5 space-y-0.5 border-l border-slate-300 ml-1.5">
                      {folders.root.map((file, rIdx) => {
                        const isSelected = activeFile?.path === file.path;
                        const isLast = rIdx === folders.root.length - 1;
                        return (
                          <button
                            key={file.path}
                            onClick={() => setSelectedFilePath(file.path)}
                            className={`w-full flex items-center gap-1.5 px-2 py-1 rounded-md text-left transition-colors ${
                              isSelected
                                ? 'bg-slate-700 text-white font-bold shadow-xs'
                                : 'text-slate-700 hover:bg-slate-200'
                            }`}
                          >
                            <span className="text-slate-400 font-mono select-none text-[11px]">
                              {isLast ? '└──' : '├──'}
                            </span>
                            <FileText
                              className={`w-3 h-3 shrink-0 ${
                                isSelected ? 'text-white' : 'text-slate-600'
                              }`}
                            />
                            <span className="truncate">{file.name}</span>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                </div>
              </div>
            ) : (
              <div>
                <div className="flex items-center gap-2 text-xs font-bold text-slate-900 mb-2.5">
                  <Layers className="w-4 h-4 text-rose-900" />
                  <span>Repository Topology (ASCII Map)</span>
                </div>
                <pre className="p-3.5 bg-white border border-slate-300 rounded-xl text-[11px] font-mono text-slate-800 overflow-x-auto whitespace-pre-wrap break-words leading-relaxed">
                  {asciiTree}
                </pre>
              </div>
            )}
          </div>
        </div>

        {/* Right Main Panel: Active File Source Viewer */}
        <div className="lg:col-span-8 space-y-4">
          {/* Active File Metadata Bar */}
          {activeFile && (
            <div className="bg-slate-100 hover:bg-slate-200/80 border border-slate-300 rounded-2xl px-5 py-4 transition-colors shadow-xs">
              <div className="flex flex-col gap-3">
                <div className="flex items-center gap-2 text-xs font-mono text-blue-900 font-bold min-w-0">
                  <Terminal className="w-4 h-4 text-rose-900 shrink-0" />
                  <span className="truncate">{activeProject.id}/{activeFile.path}</span>
                  <span className="px-2 py-0.5 rounded bg-slate-200 text-slate-800 border border-slate-300 text-[10px] uppercase shrink-0">
                    {activeFile.language}
                  </span>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-1.5">
                    {activeFile.language === 'ipynb' && (
                      <div className="inline-flex rounded-md bg-slate-200 p-0.5 border border-slate-300 text-[10px] font-semibold">
                        <button
                          type="button"
                          onClick={() => setNotebookViewMode('cells')}
                          className={`px-2 py-0.5 rounded transition-colors cursor-pointer ${
                            notebookViewMode === 'cells'
                              ? 'bg-slate-700 text-white shadow-2xs'
                              : 'text-slate-700 hover:text-slate-900'
                          }`}
                        >
                          Colab / Jupyter Cells
                        </button>
                        <button
                          type="button"
                          onClick={() => setNotebookViewMode('json')}
                          className={`px-2 py-0.5 rounded transition-colors cursor-pointer ${
                            notebookViewMode === 'json'
                              ? 'bg-slate-700 text-white shadow-2xs'
                              : 'text-slate-700 hover:text-slate-900'
                          }`}
                        >
                          Raw .ipynb JSON
                        </button>
                      </div>
                    )}

                    {activeFile.language === 'python' && (
                      <button
                        type="button"
                        onClick={() => handleCopyCell(`pct-${activeFile.path}`, buildColabPercentScript(activeProject))}
                        className="px-2 py-1 bg-slate-200 hover:bg-slate-300 text-slate-800 border border-slate-300 rounded-md text-[10px] font-semibold flex items-center gap-1 transition-colors cursor-pointer"
                        title="Copy full pipeline formatted with # %% Colab/Jupyter cells"
                      >
                        {copiedCellId === `pct-${activeFile.path}` ? (
                          <>
                            <Check className="w-3 h-3 text-emerald-700" />
                            <span>Copied # %% Cells!</span>
                          </>
                        ) : (
                          <>
                            <BookOpen className="w-3 h-3 text-slate-600" />
                            <span>Copy # %% Colab Script</span>
                          </>
                        )}
                      </button>
                    )}
                  </div>

                  <div className="flex items-center gap-1.5 ml-auto">
                    {/* RO / RW Live Editor Mode Toggle */}
                    <div className="inline-flex rounded-md bg-slate-200 p-0.5 border border-slate-300 text-[10px] font-semibold shrink-0">
                      <button
                        type="button"
                        onClick={() => setEditorMode('RO')}
                        className={`px-2 py-0.5 rounded transition-colors cursor-pointer ${
                          editorMode === 'RO'
                            ? 'bg-slate-700 text-white shadow-2xs font-bold'
                            : 'text-slate-700 hover:text-slate-900'
                        }`}
                        title="Read-Only Mode (Syntax Highlighted)"
                      >
                        RO
                      </button>
                      <button
                        type="button"
                        onClick={() => setEditorMode('RW')}
                        className={`px-2 py-0.5 rounded transition-colors cursor-pointer ${
                          editorMode === 'RW'
                            ? 'bg-slate-700 text-white shadow-2xs font-bold'
                            : 'text-slate-700 hover:text-slate-900'
                        }`}
                        title="Read-Write Live Editor Mode"
                      >
                        RW (Live Edit)
                      </button>
                    </div>

                    {isFileModified && (
                      <button
                        type="button"
                        onClick={() => {
                          setFileEdits((prev) => {
                            const next = { ...prev };
                            delete next[activeFileKey];
                            return next;
                          });
                        }}
                        className="px-2 py-0.5 bg-slate-200 hover:bg-slate-300 text-slate-800 rounded border border-slate-300 text-[10px] font-semibold transition-colors cursor-pointer"
                        title="Discard changes and reset to original file content"
                      >
                        Reset
                      </button>
                    )}

                    {/* Font Size Adjusters (+ / -) */}
                    <div className="flex items-center bg-slate-200 border border-slate-300 rounded-md overflow-hidden shadow-xs">
                      <button
                        onClick={() => setCodeFontSize((prev) => Math.max(12, prev - 2))}
                        className="px-1.5 py-1 hover:bg-slate-300 text-slate-800 text-[10px] font-bold flex items-center transition-colors cursor-pointer"
                        title="Decrease font size (-)"
                      >
                        <Minus className="w-3 h-3" />
                      </button>
                      <span className="px-1.5 text-[10px] font-mono font-semibold text-slate-700 select-none">
                        {codeFontSize}px
                      </span>
                      <button
                        onClick={() => setCodeFontSize((prev) => Math.min(24, prev + 2))}
                        className="px-1.5 py-1 hover:bg-slate-300 text-slate-800 text-[10px] font-bold flex items-center transition-colors cursor-pointer"
                        title="Increase font size (+)"
                      >
                        <Plus className="w-3 h-3" />
                      </button>
                    </div>

                    <button
                      onClick={handleCopyFile}
                      className="px-2 py-1 bg-slate-200 hover:bg-slate-300 text-slate-900 border border-slate-300 rounded-md text-[10px] font-semibold flex items-center gap-1 transition-colors shadow-xs cursor-pointer"
                    >
                      {copiedFile ? (
                        <>
                          <Check className="w-3 h-3 text-emerald-700" />
                          <span className="text-emerald-800 font-bold">Copied File!</span>
                        </>
                      ) : (
                        <>
                          <Copy className="w-3 h-3" />
                          <span>Copy File</span>
                        </>
                      )}
                    </button>
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* Code Window: Colab / Jupyter Notebook Cell Renderer OR VS Code Syntax Highlighting */}
          {activeFile && activeFile.language === 'ipynb' && notebookViewMode === 'cells' ? (
            <div className="bg-slate-300/85 rounded-2xl border border-slate-400/70 overflow-hidden shadow-sm">
              <div className="bg-slate-300 px-5 py-3 border-b border-slate-400/70 flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span className="w-2.5 h-2.5 rounded-full bg-amber-500" />
                  <span className="text-xs font-mono text-amber-950 font-semibold">
                    {activeFile.path}
                  </span>
                  <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-amber-100 text-amber-900 border border-amber-300 font-semibold">
                    Google Colab / Jupyter nbformat 4.5
                  </span>
                </div>
                <div className="flex items-center gap-3">
                  <span className="text-[11px] font-mono text-slate-700 font-medium">
                    {notebookCells.length} cells
                  </span>
                  <button
                    type="button"
                    onClick={() => downloadProjectNotebook(activeProject)}
                    className="px-2.5 py-1 rounded-lg bg-slate-700 hover:bg-slate-600 text-white text-[11px] font-semibold flex items-center gap-1 transition-colors cursor-pointer"
                  >
                    <Download className="w-3 h-3" />
                    <span>Download .ipynb</span>
                  </button>
                </div>
              </div>
              <div className="p-4 space-y-4 max-h-[680px] overflow-y-auto bg-slate-200">
                {notebookCells.map((cell, cIdx) => (
                  <div
                    key={cell.id}
                    className="rounded-xl border border-slate-400/60 overflow-hidden shadow-2xs bg-slate-300/85"
                  >
                    <div className="px-3.5 py-2 bg-slate-300 border-b border-slate-400/60 flex items-center justify-between gap-2">
                      <div className="flex items-center gap-2 text-[11px] font-mono">
                        {cell.cellType === 'code' ? (
                          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-indigo-100 text-indigo-900 border border-indigo-300 font-bold">
                            <Play className="w-2.5 h-2.5 fill-current" />
                            <span>In [{cIdx + 1}]</span>
                          </span>
                        ) : (
                          <span className="px-2 py-0.5 rounded bg-emerald-100 text-emerald-900 border border-emerald-300 font-bold">
                            Markdown [{cIdx + 1}]
                          </span>
                        )}
                        {cell.title && (
                          <span className="text-slate-900 font-semibold truncate">{cell.title}</span>
                        )}
                      </div>
                      <button
                        type="button"
                        onClick={() => handleCopyCell(cell.id, cell.source)}
                        className="text-[11px] font-mono text-slate-800 hover:text-slate-950 px-2 py-0.5 rounded bg-white hover:bg-slate-50 border border-slate-400/60 flex items-center gap-1 transition-colors cursor-pointer shrink-0"
                      >
                        {copiedCellId === cell.id ? (
                          <>
                            <Check className="w-3 h-3 text-emerald-700" />
                            <span className="text-emerald-800 font-semibold">Copied</span>
                          </>
                        ) : (
                          <>
                            <Copy className="w-3 h-3" />
                            <span>Copy Cell</span>
                          </>
                        )}
                      </button>
                    </div>
                    <div
                      className={`p-4 font-mono overflow-x-auto whitespace-pre-wrap break-words leading-relaxed bg-slate-300/80 ${
                        cell.cellType === 'markdown' ? 'text-slate-800' : 'text-slate-950'
                      }`}
                      style={{ fontSize: `${Math.max(13, codeFontSize - 1)}px` }}
                    >
                      {cell.cellType === 'code' ? <code>{highlightCodeToJSX(cell.source)}</code> : cell.source}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          ) : (
            activeFile && (
              <div className="bg-slate-300/85 rounded-2xl border border-slate-400/70 overflow-hidden shadow-sm">
                <div className="bg-slate-300 px-5 py-3 border-b border-slate-400/70 flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <span className="w-2.5 h-2.5 rounded-full bg-rose-500" />
                    <span className="w-2.5 h-2.5 rounded-full bg-amber-400" />
                    <span className="w-2.5 h-2.5 rounded-full bg-emerald-500" />
                    <span className="ml-2 text-xs font-mono text-slate-900 font-semibold">
                      {activeFile.path}
                    </span>
                    {isFileModified && (
                      <span className="px-1.5 py-0.5 rounded bg-amber-200 text-amber-950 font-mono text-[9px] font-bold border border-amber-300">
                        Modified (RW)
                      </span>
                    )}
                  </div>
                  <div className="flex items-center gap-3">
                    <span className="text-[11px] font-mono text-slate-700 font-medium">
                      {currentFileContent.split('\n').length} lines
                    </span>
                    <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-slate-200 text-slate-800 border border-slate-300 font-bold uppercase">
                      {editorMode} Mode
                    </span>
                  </div>
                </div>

                {editorMode === 'RW' ? (
                  <div className="relative bg-slate-900 text-slate-100 overflow-hidden shadow-inner">
                    <div className="bg-slate-800 px-4 py-1.5 text-[10px] font-mono text-emerald-400 border-b border-slate-700 flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-3">
                        <span>LIVE CODE EDITOR (Read-Write Mode Active — Edits update ZIP bundle &amp; Git push instantly)</span>
                        {autoSaveStatus && (
                          <span className="px-1.5 py-0.2 rounded bg-emerald-900 text-emerald-200 text-[9.5px] font-bold animate-pulse">
                            {autoSaveStatus}
                          </span>
                        )}
                        {lastSavedTimestamp && !autoSaveStatus && (
                          <span className="text-slate-400 text-[9.5px]">
                            Last saved: {lastSavedTimestamp.toLocaleTimeString()}
                          </span>
                        )}
                      </div>
                      <div className="flex items-center gap-3">
                        <span>{currentFileContent.length} characters</span>
                        <button
                          type="button"
                          onClick={handleSaveCode}
                          className="px-2.5 py-0.5 rounded bg-emerald-700 hover:bg-emerald-600 text-white font-semibold text-[10px] flex items-center gap-1 transition-colors cursor-pointer shadow-xs"
                          title="Save code changes immediately"
                        >
                          <Check className="w-3 h-3" />
                          <span>Save Code</span>
                        </button>
                      </div>
                    </div>
                    <textarea
                      value={currentFileContent}
                      onChange={(e) => {
                        if (!activeFileKey) return;
                        setFileEdits((prev) => ({ ...prev, [activeFileKey]: e.target.value }));
                      }}
                      className="w-full h-[620px] p-4 bg-slate-950 text-emerald-300 font-mono text-xs leading-relaxed resize-none focus:outline-none focus:ring-1 focus:ring-emerald-500 selection:bg-emerald-500 selection:text-slate-900"
                      style={{ fontSize: `${codeFontSize}px` }}
                      spellCheck={false}
                    />
                  </div>
                ) : (
                  <div
                    className="p-5 font-mono overflow-x-auto whitespace-pre-wrap break-words leading-relaxed max-h-[680px] bg-slate-300/80 text-slate-950"
                    style={{ fontSize: `${codeFontSize}px` }}
                  >
                    <code>{highlightCodeToJSX(currentFileContent)}</code>
                  </div>
                )}
              </div>
            )
          )}
        </div>
      </div>

      {/* Git & Google Colab / Jupyter Upload Modal */}
      {showGitModal && (
        <div className="fixed inset-0 z-50 bg-slate-900/60 backdrop-blur-xs flex items-center justify-center p-4">
          <div className="bg-white rounded-2xl max-w-2xl w-full border border-slate-300 shadow-2xl overflow-hidden animate-in fade-in zoom-in-95 duration-150">
            {/* Modal Header */}
            <div className="p-6 border-b border-slate-200 flex items-center justify-between bg-slate-50">
              <div className="flex items-center gap-3">
                <div className="w-10 h-10 rounded-xl bg-blue-100 border border-blue-200 flex items-center justify-center text-blue-900">
                  <GitBranch className="w-5 h-5" />
                </div>
                <div>
                  <h3 className="text-lg font-bold text-slate-900">
                    Run &ldquo;{activeProject.title}&rdquo; in VS Code, GitHub &amp; Colab
                  </h3>
                  <p className="text-xs text-slate-600">
                    GitHub Actions executable (with workflow_dispatch), VS Code launch configs, Codespaces devcontainer, and Colab .ipynb
                  </p>
                </div>
              </div>
              <button
                onClick={() => setShowGitModal(false)}
                className="w-8 h-8 rounded-lg text-slate-400 hover:text-slate-700 hover:bg-slate-200/70 flex items-center justify-center transition-colors cursor-pointer"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            {/* Modal Body */}
            <div className="p-6 space-y-5 max-h-[75vh] overflow-y-auto">
              {/* VS Code & GitHub Codespaces 1-Click Execution */}
              <div className="bg-sky-50 border border-sky-300 rounded-xl p-4 space-y-2.5">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold text-sky-950 flex items-center gap-1.5">
                    <Terminal className="w-4 h-4 text-sky-700" />
                    <span>VS Code Desktop &amp; GitHub Codespaces (1-Click Run &amp; Debug)</span>
                  </span>
                  <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-sky-100 text-sky-950 font-bold border border-sky-300">
                    .vscode + .devcontainer
                  </span>
                </div>
                <ul className="text-xs text-sky-950 space-y-1.5 list-disc list-inside leading-relaxed">
                  <li>
                    <strong>VS Code Desktop:</strong> Unzip the repo and run <code className="font-mono bg-sky-100 px-1 py-0.5 rounded">code .</code>. Pre-configured <code className="font-mono">.vscode/launch.json</code> allows hitting <kbd className="px-1 py-0.5 bg-white border border-sky-300 rounded font-mono font-bold text-[10px]">F5</kbd> immediately to launch the pipeline CLI, run tests, or start the FastAPI server.
                  </li>
                  <li>
                    <strong>GitHub Codespaces (Instant Cloud IDE):</strong> Push to GitHub and click <em>Create codespace on main</em>. The bundled <code className="font-mono">.devcontainer/devcontainer.json</code> automatically boots Python 3.11, installs requirements, sets up debuggers, and forwards port 8000.
                  </li>
                  <li>
                    <strong>VS Code Tasks:</strong> Run <kbd className="px-1 py-0.5 bg-white border border-sky-300 rounded font-mono font-bold text-[10px]">Ctrl+Shift+B</kbd> to execute pipeline build &amp; test automation defined in <code className="font-mono">.vscode/tasks.json</code>.
                  </li>
                </ul>
              </div>

              {/* GitHub Executable Actions CI (workflow_dispatch) */}
              <div className="bg-emerald-50 border border-emerald-300 rounded-xl p-4 space-y-2.5">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold text-emerald-950 flex items-center gap-1.5">
                    <Zap className="w-4 h-4 text-emerald-700" />
                    <span>GitHub Actions CI &amp; 1-Click Execution (workflow_dispatch)</span>
                  </span>
                  <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-emerald-100 text-emerald-950 font-bold border border-emerald-300">
                    GitHub Executable
                  </span>
                </div>
                <p className="text-xs text-emerald-950 leading-relaxed">
                  The repository at <code className="font-mono font-semibold">.github/workflows/ci.yml</code> is fully configured for automated execution on GitHub:
                </p>
                <ol className="text-xs text-emerald-950 space-y-1 list-decimal list-inside leading-relaxed">
                  <li>
                    <strong>Continuous Integration:</strong> Runs automatically on every push or pull request to <code className="font-mono">main</code>.
                  </li>
                  <li>
                    <strong>Manual 1-Click Trigger:</strong> In your GitHub repo, go to the <strong>Actions</strong> tab → select <strong>CI Pipeline</strong> → click <strong>Run workflow</strong> to execute the full pipeline CLI and pytest suite on GitHub's cloud runners.
                  </li>
                  <li>
                    <strong>GitHub CLI:</strong> Run <code className="font-mono bg-emerald-100 px-1 py-0.5 rounded">gh workflow run "CI Pipeline" --ref main</code> directly from your terminal.
                  </li>
                </ol>
              </div>

              {/* Google Colab & Jupyter Direct Upload */}
              <div className="bg-amber-50 border border-amber-300 rounded-xl p-4 space-y-2.5">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold text-amber-950 flex items-center gap-1.5">
                    <BookOpen className="w-4 h-4 text-amber-700" />
                    <span>Google Colab &amp; Jupyter Notebook (.ipynb)</span>
                  </span>
                  <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-amber-100 text-amber-950 font-bold border border-amber-300">
                    nbformat v4.5
                  </span>
                </div>
                <ol className="text-xs text-amber-950 space-y-1 list-decimal list-inside leading-relaxed">
                  <li>
                    Click <strong>Download .ipynb (Colab / Jupyter)</strong> to save <code className="font-mono font-semibold">{activeProject.id}_colab.ipynb</code>.
                  </li>
                  <li>
                    <strong>Google Colab:</strong> Open <code className="font-mono">colab.research.google.com</code> → <strong>File → Upload notebook</strong> → select the downloaded file.
                  </li>
                  <li>
                    <strong>Jupyter / JupyterLab:</strong> Run <code className="font-mono">jupyter notebook notebooks/{activeProject.id}_colab.ipynb</code>.
                  </li>
                </ol>
              </div>

              {/* Option 3: Quick 1-Click Setup with setup_git.sh */}
              <div className="bg-slate-50 border border-slate-300 rounded-xl p-4 space-y-2.5">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold text-slate-900 flex items-center gap-1.5">
                    <Terminal className="w-4 h-4 text-blue-900" />
                    <span>Automated Git Setup &amp; Push CLI</span>
                  </span>
                  <button
                    onClick={handleCopyGitScript}
                    className="text-xs font-semibold text-blue-900 hover:underline flex items-center gap-1 cursor-pointer"
                  >
                    {copiedGitScript ? <Check className="w-3.5 h-3.5 text-emerald-600" /> : <Copy className="w-3.5 h-3.5" />}
                    <span>{copiedGitScript ? 'Copied' : 'Copy Commands'}</span>
                  </button>
                </div>
                <div className="bg-slate-300/85 border border-slate-400/70 rounded-lg p-3.5 font-mono text-[11px] text-slate-900 overflow-x-auto whitespace-pre leading-relaxed">
                  {generateGitPushCommands(activeProject)}
                </div>
              </div>

              {/* Readiness Checklist */}
              <div className="space-y-2">
                <span className="text-xs font-bold text-slate-900 uppercase tracking-wider block">
                  VS Code &amp; GitHub Executable Readiness Checklist
                </span>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-xs">
                  <div className="p-2.5 rounded-lg bg-sky-50 border border-sky-200 text-sky-950 flex items-center gap-2">
                    <Check className="w-4 h-4 text-sky-600 shrink-0" />
                    <span>.vscode/launch.json (F5 Debuggers)</span>
                  </div>
                  <div className="p-2.5 rounded-lg bg-sky-50 border border-sky-200 text-sky-950 flex items-center gap-2">
                    <Check className="w-4 h-4 text-sky-600 shrink-0" />
                    <span>.devcontainer/devcontainer.json (Codespaces)</span>
                  </div>
                  <div className="p-2.5 rounded-lg bg-emerald-50 border border-emerald-200 text-emerald-900 flex items-center gap-2">
                    <Check className="w-4 h-4 text-emerald-600 shrink-0" />
                    <span>GitHub Actions CI (workflow_dispatch)</span>
                  </div>
                  <div className="p-2.5 rounded-lg bg-amber-50 border border-amber-200 text-amber-950 flex items-center gap-2">
                    <Check className="w-4 h-4 text-amber-600 shrink-0" />
                    <span>notebooks/{activeProject.id}_colab.ipynb</span>
                  </div>
                  <div className="p-2.5 rounded-lg bg-slate-100 border border-slate-300 text-slate-900 flex items-center gap-2">
                    <Check className="w-4 h-4 text-indigo-700 shrink-0" />
                    <span>requirements.txt &amp; pyproject.toml</span>
                  </div>
                  <div className="p-2.5 rounded-lg bg-slate-100 border border-slate-300 text-slate-900 flex items-center gap-2">
                    <Check className="w-4 h-4 text-indigo-700 shrink-0" />
                    <span>src/main.py &amp; src/serve_api.py</span>
                  </div>
                </div>
              </div>
            </div>

            {/* Modal Footer */}
            <div className="p-5 border-t border-slate-200 bg-slate-50 flex flex-wrap items-center justify-between gap-3">
              <button
                onClick={() => setShowGitModal(false)}
                className="px-4 py-2 bg-slate-200 hover:bg-slate-300 text-slate-800 rounded-xl text-xs font-semibold transition-colors cursor-pointer"
              >
                Close
              </button>
              <div className="flex flex-wrap items-center gap-2">
                <button
                  onClick={() => downloadProjectNotebook(activeProject)}
                  className="px-4 py-2 bg-slate-100 hover:bg-slate-200 text-slate-800 border border-slate-300 rounded-xl text-xs font-semibold flex items-center gap-2 transition-colors shadow-xs cursor-pointer"
                >
                  <BookOpen className="w-4 h-4 text-slate-600" />
                  <span>Download .ipynb</span>
                </button>
                <button
                  onClick={handleDownloadZip}
                  disabled={isDownloadingZip}
                  className="px-5 py-2 bg-slate-700 hover:bg-slate-600 disabled:opacity-60 text-white rounded-xl text-xs font-semibold flex items-center gap-2 transition-colors shadow-xs cursor-pointer"
                >
                  <Download className="w-4 h-4" />
                  <span>{isDownloadingZip ? 'Downloading...' : 'Download Git Repo (.zip)'}</span>
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Push Individual Project Directory to Git Modal */}
      {showPushGitModal && (
        <div className="fixed inset-0 z-50 bg-slate-900/65 backdrop-blur-xs flex items-center justify-center p-4">
          <div className="bg-white rounded-2xl max-w-2xl w-full border border-slate-300 shadow-2xl overflow-hidden animate-in fade-in zoom-in-95 duration-150">
            {/* Modal Header */}
            <div className="p-5 border-b border-slate-200 flex items-center justify-between bg-slate-50">
              <div className="flex items-center gap-3">
                <div className="w-10 h-10 rounded-xl bg-indigo-100 border border-indigo-200 flex items-center justify-center text-indigo-900">
                  <FolderGit2 className="w-5 h-5" />
                </div>
                <div>
                  <h3 className="text-base font-bold text-slate-900">
                    Push Project Directory to Git
                  </h3>
                  <p className="text-xs text-slate-600">
                    Commits <code className="font-mono font-semibold text-indigo-900">{activeProject.id}/</code> ({repoFiles.length} files: docs, specs, code &amp; notebooks) as its own directory in Git
                  </p>
                </div>
              </div>
              <button
                type="button"
                onClick={() => setShowPushGitModal(false)}
                className="w-8 h-8 rounded-lg text-slate-400 hover:text-slate-700 hover:bg-slate-200/70 flex items-center justify-center transition-colors cursor-pointer"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            <form onSubmit={handlePushToGit} className="p-5 space-y-4 max-h-[78vh] overflow-y-auto">
              {/* What's Inside the Project Directory */}
              <div className="bg-slate-50 border border-slate-200 rounded-xl p-3.5 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-bold uppercase tracking-wider text-slate-800">
                    Directory Layout in Git: <code className="font-mono text-indigo-900">{activeProject.id}/</code>
                  </span>
                  <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-emerald-100 text-emerald-900 border border-emerald-300 font-bold">
                    {repoFiles.length} Files Ready
                  </span>
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 text-[11px]">
                  <div className="bg-white border border-slate-200 rounded-lg p-2">
                    <div className="font-bold text-slate-900 mb-0.5">Documentation</div>
                    <div className="text-slate-600 font-mono text-[10px]">
                      README.md, docs/DOCUMENTATION.md, docs/WHITEPAPER.md
                    </div>
                  </div>
                  <div className="bg-white border border-slate-200 rounded-lg p-2">
                    <div className="font-bold text-slate-900 mb-0.5">Details &amp; Financials</div>
                    <div className="text-slate-600 font-mono text-[10px]">
                      metadata/project_details.json, docs/ECONOMICS_20YR_TCO.md, configs/
                    </div>
                  </div>
                  <div className="bg-white border border-slate-200 rounded-lg p-2">
                    <div className="font-bold text-slate-900 mb-0.5">Code &amp; CI</div>
                    <div className="text-slate-600 font-mono text-[10px]">
                      src/, tests/, notebooks/*.ipynb, .vscode/, .github/workflows/
                    </div>
                  </div>
                </div>
              </div>

              {/* Git Directory Layout Mode */}
              <div className="space-y-1.5">
                <label className="text-xs font-bold text-slate-900 block">
                  Git Target Mode
                </label>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                  <button
                    type="button"
                    onClick={() => handleModeChange('directory_in_repo')}
                    className={`p-3 rounded-xl border text-left transition-all cursor-pointer ${
                      pushMode === 'directory_in_repo'
                        ? 'bg-indigo-50 border-indigo-600 ring-1 ring-indigo-600'
                        : 'bg-white border-slate-300 hover:bg-slate-50'
                    }`}
                  >
                    <div className="text-xs font-bold text-slate-900">
                      One Directory Per Project (Shared Repo)
                    </div>
                    <div className="text-[11px] text-slate-600 mt-0.5">
                      Pushes to <code className="font-mono text-indigo-900">{gitRepo || 'repo'}/{activeProject.id}/</code> alongside your other projects.
                    </div>
                  </button>

                  <button
                    type="button"
                    onClick={() => handleModeChange('separate_project_repo')}
                    className={`p-3 rounded-xl border text-left transition-all cursor-pointer ${
                      pushMode === 'separate_project_repo'
                        ? 'bg-indigo-50 border-indigo-600 ring-1 ring-indigo-600'
                        : 'bg-white border-slate-300 hover:bg-slate-50'
                    }`}
                  >
                    <div className="text-xs font-bold text-slate-900">
                      Separate Project Repository
                    </div>
                    <div className="text-[11px] text-slate-600 mt-0.5">
                      Creates/updates repo <code className="font-mono text-indigo-900">{activeProject.id}</code> with folder <code className="font-mono">{activeProject.id}/</code>.
                    </div>
                  </button>
                </div>
              </div>

              {/* GitHub Secrets Status Notice */}
              {gitStatus && !gitStatus.githubConfigured && (
                <div className="bg-amber-50 border border-amber-300 rounded-xl p-3 text-xs text-amber-950 flex items-start gap-2.5">
                  <AlertCircle className="w-4 h-4 text-amber-700 shrink-0 mt-0.5" />
                  <div className="space-y-1">
                    <div className="font-bold">Direct GitHub Push Requires Server Secret</div>
                    <p className="text-[11px] leading-relaxed">
                      Add <code className="font-mono bg-amber-100 px-1 rounded">GITHUB_TOKEN</code> (with <code className="font-mono">repo</code> scope) in the environment Secrets panel for 1-click GitHub commits, or use <strong>Download Directory (.zip)</strong> below to push with Git CLI right away.
                    </p>
                  </div>
                </div>
              )}

              {/* Repository Coordinates */}
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                <div>
                  <label className="text-[11px] font-semibold text-slate-700 block mb-1">
                    GitHub Owner / Org
                  </label>
                  <input
                    type="text"
                    value={gitOwner}
                    onChange={(e) => setGitOwner(e.target.value)}
                    placeholder="Auto (token user)"
                    className="w-full px-3 py-2 text-xs bg-white border border-slate-300 rounded-lg focus:outline-none focus:border-indigo-700 font-mono"
                  />
                </div>
                <div>
                  <label className="text-[11px] font-semibold text-slate-700 block mb-1">
                    Target Repository Name
                  </label>
                  <input
                    type="text"
                    required
                    value={gitRepo}
                    onChange={(e) => setGitRepo(e.target.value)}
                    placeholder={activeProject.id}
                    className="w-full px-3 py-2 text-xs bg-white border border-slate-300 rounded-lg focus:outline-none focus:border-indigo-700 font-mono"
                  />
                </div>
                <div>
                  <label className="text-[11px] font-semibold text-slate-700 block mb-1">
                    Target Branch
                  </label>
                  <input
                    type="text"
                    required
                    value={gitBranch}
                    onChange={(e) => setGitBranch(e.target.value)}
                    placeholder="main"
                    className="w-full px-3 py-2 text-xs bg-white border border-slate-300 rounded-lg focus:outline-none focus:border-indigo-700 font-mono"
                  />
                </div>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-12 gap-3 items-end">
                <div className="sm:col-span-9">
                  <label className="text-[11px] font-semibold text-slate-700 block mb-1">
                    Commit Message
                  </label>
                  <input
                    type="text"
                    value={gitCommitMsg}
                    onChange={(e) => setGitCommitMsg(e.target.value)}
                    className="w-full px-3 py-2 text-xs bg-white border border-slate-300 rounded-lg focus:outline-none focus:border-indigo-700 font-mono"
                  />
                </div>
                <div className="sm:col-span-3">
                  <label className="flex items-center gap-2 px-3 py-2 rounded-lg border border-slate-300 bg-slate-50 text-xs font-semibold text-slate-800 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={gitPrivate}
                      onChange={(e) => setGitPrivate(e.target.checked)}
                      className="rounded border-slate-400"
                    />
                    <span>Private Repo</span>
                  </label>
                </div>
              </div>

              {pushError && (
                <div className="p-3 rounded-xl bg-rose-50 border border-rose-300 text-rose-900 text-xs flex items-start gap-2">
                  <AlertCircle className="w-4 h-4 text-rose-700 shrink-0 mt-0.5" />
                  <span>{pushError}</span>
                </div>
              )}

              {pushResult && (
                <div className="p-3.5 rounded-xl bg-emerald-50 border border-emerald-300 text-emerald-950 text-xs space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="font-bold flex items-center gap-1.5">
                      <Check className="w-4 h-4 text-emerald-700" />
                      <span>
                        Pushed <code className="font-mono">{pushResult.directoryName}/</code> ({pushResult.filesCommitted} files) to {pushResult.owner}/{pushResult.repo}
                      </span>
                    </span>
                    {pushResult.createdRepository && (
                      <span className="px-2 py-0.5 rounded bg-emerald-200 text-emerald-950 text-[10px] font-bold">
                        New Repo Created
                      </span>
                    )}
                  </div>
                  <div className="flex flex-wrap items-center gap-3 pt-1">
                    <a
                      href={pushResult.directoryUrl}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="inline-flex items-center gap-1 font-semibold text-indigo-900 hover:underline"
                    >
                      <span>Open Directory in Git</span>
                      <ExternalLink className="w-3.5 h-3.5" />
                    </a>
                    <a
                      href={pushResult.commitUrl}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="inline-flex items-center gap-1 font-semibold text-emerald-900 hover:underline"
                    >
                      <span>View Commit ({pushResult.commitSha.slice(0, 7)})</span>
                      <ExternalLink className="w-3.5 h-3.5" />
                    </a>
                  </div>
                </div>
              )}

              {pushedHistory.length > 0 && (
                <div className="border-t border-slate-200 pt-3 space-y-1.5">
                  <div className="text-[11px] font-bold uppercase tracking-wider text-slate-600">
                    Pushed Project Directories (Session)
                  </div>
                  <div className="space-y-1">
                    {pushedHistory.map((item) => (
                      <div
                        key={`${item.repo}-${item.projectId}`}
                        className="flex items-center justify-between text-[11px] bg-slate-50 border border-slate-200 rounded-lg px-2.5 py-1.5"
                      >
                        <span className="font-mono text-slate-800">
                          {item.repo}/<strong>{item.projectId}/</strong> ({item.filesCommitted} files)
                        </span>
                        <a
                          href={item.directoryUrl}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="text-indigo-800 hover:underline font-semibold inline-flex items-center gap-1"
                        >
                          <span>View</span>
                          <ExternalLink className="w-3 h-3" />
                        </a>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Footer Buttons */}
              <div className="pt-3 border-t border-slate-200 flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={handleDownloadZip}
                    disabled={isDownloadingZip}
                    className="px-3 py-2 bg-slate-100 hover:bg-slate-200 disabled:opacity-60 text-slate-800 border border-slate-300 rounded-xl text-xs font-semibold flex items-center gap-1.5 transition-colors cursor-pointer"
                  >
                    <Download className="w-3.5 h-3.5 text-slate-600" />
                    <span>{isDownloadingZip ? 'Zipping...' : `Download ${activeProject.id}/ (.zip)`}</span>
                  </button>
                  <button
                    type="button"
                    onClick={handleCopyGitScript}
                    className="px-3 py-2 bg-slate-200 hover:bg-slate-300 text-slate-900 rounded-xl text-xs font-semibold flex items-center gap-1.5 transition-colors cursor-pointer"
                  >
                    {copiedGitScript ? <Check className="w-3.5 h-3.5 text-emerald-700" /> : <Terminal className="w-3.5 h-3.5" />}
                    <span>{copiedGitScript ? 'Copied CLI' : 'Copy Git CLI'}</span>
                  </button>
                </div>

                <button
                  type="submit"
                  disabled={isPushingGit}
                  className="px-4 py-2 bg-slate-700 hover:bg-slate-600 disabled:opacity-60 text-white rounded-xl text-xs font-semibold flex items-center gap-2 transition-colors shadow-xs cursor-pointer"
                >
                  {isPushingGit ? (
                    <>
                      <Loader2 className="w-4 h-4 animate-spin" />
                      <span>Pushing {activeProject.id}/...</span>
                    </>
                  ) : (
                    <>
                      <UploadCloud className="w-4 h-4 text-slate-200" />
                      <span>Push {activeProject.id}/ to GitHub</span>
                    </>
                  )}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}
