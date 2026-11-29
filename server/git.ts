export type GitPushMode = 'directory_in_repo' | 'separate_project_repo';

export interface GitPushFileInput {
  path: string;
  content: string;
}

export interface GitPushProjectRequest {
  projectId: string;
  projectTitle: string;
  mode: GitPushMode;
  owner?: string;
  repo?: string;
  branch?: string;
  commitMessage?: string;
  isPrivate?: boolean;
  createRepoIfMissing?: boolean;
  files: GitPushFileInput[];
}

export interface GitStatusResponse {
  githubConfigured: boolean;
  defaultOwner: string;
  defaultRepo: string;
  defaultBranch: string;
}

export interface GitPushProjectResponse {
  success: boolean;
  owner: string;
  repo: string;
  branch: string;
  mode: GitPushMode;
  directoryName: string;
  directoryUrl: string;
  repoUrl: string;
  commitSha: string;
  commitUrl: string;
  filesCommitted: number;
  createdRepository: boolean;
}

const GITHUB_API_BASE = 'https://api.github.com';
const PROJECT_ID_RE = /^[a-z0-9][a-z0-9-]{1,79}$/;
const OWNER_RE = /^[A-Za-z0-9](?:[A-Za-z0-9]|-(?=[A-Za-z0-9])){0,38}$/;
const REPO_RE = /^[A-Za-z0-9._-]{1,100}$/;
const BRANCH_RE = /^[A-Za-z0-9._/-]{1,80}$/;
const FILE_PATH_RE = /^[A-Za-z0-9._-]+(?:\/[A-Za-z0-9._-]+)*$/;

const MAX_FILES_PER_PUSH = 80;
const MAX_FILE_BYTES = 512 * 1024;

function getGitHubToken(): string {
  return (process.env.GITHUB_TOKEN || '').trim();
}

export function getGitStatus(): GitStatusResponse {
  return {
    githubConfigured: Boolean(getGitHubToken()),
    defaultOwner: (process.env.GITHUB_DEFAULT_OWNER || '').trim(),
    defaultRepo: (process.env.GITHUB_DEFAULT_REPO || 'ai-ml-research-portfolio').trim(),
    defaultBranch: (process.env.GITHUB_DEFAULT_BRANCH || 'main').trim() || 'main',
  };
}

function validateSafeRelativePath(rawPath: string): string {
  const normalized = String(rawPath || '').trim();
  if (
    !normalized ||
    normalized.startsWith('/') ||
    normalized.includes('\\') ||
    normalized.includes('\0') ||
    normalized.includes('..') ||
    normalized === '.git' ||
    normalized.startsWith('.git/') ||
    !FILE_PATH_RE.test(normalized)
  ) {
    throw new Error(`Invalid file path rejected: "${normalized.slice(0, 64)}"`);
  }
  return normalized;
}

function validateBranch(rawBranch: string): string {
  const b = String(rawBranch || 'main').trim();
  if (
    !b ||
    b.startsWith('/') ||
    b.endsWith('/') ||
    b.includes('..') ||
    b.includes('//') ||
    !BRANCH_RE.test(b)
  ) {
    throw new Error('Invalid Git branch name.');
  }
  return b;
}

async function githubApi<T>(
  token: string,
  apiPath: string,
  init: RequestInit = {}
): Promise<{ ok: boolean; status: number; data: T }> {
  const targetUrl = new URL(apiPath, GITHUB_API_BASE);
  if (targetUrl.origin !== GITHUB_API_BASE) {
    throw new Error('Blocked non-GitHub API request target.');
  }

  const res = await fetch(targetUrl.toString(), {
    ...init,
    headers: {
      Accept: 'application/vnd.github+json',
      Authorization: `Bearer ${token}`,
      'X-GitHub-Api-Version': '2022-11-28',
      'User-Agent': 'aistudio-ml-git-publisher',
      ...(init.body ? { 'Content-Type': 'application/json' } : {}),
      ...(init.headers || {}),
    },
  });

  const text = await res.text();
  let parsed: any = {};
  if (text) {
    try {
      parsed = JSON.parse(text);
    } catch {
      parsed = { message: text };
    }
  }

  return {
    ok: res.ok,
    status: res.status,
    data: parsed as T,
  };
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

export async function pushProjectDirectoryToGitHub(
  input: GitPushProjectRequest
): Promise<GitPushProjectResponse> {
  const token = getGitHubToken();
  if (!token) {
    throw new Error(
      'GITHUB_TOKEN is not configured in server environment secrets. Add GITHUB_TOKEN in AI Studio Secrets or use the Directory ZIP download fallback.'
    );
  }

  const projectId = String(input.projectId || '').trim();
  if (!PROJECT_ID_RE.test(projectId)) {
    throw new Error('Invalid projectId format. Use lowercase letters, numbers, and hyphens.');
  }

  const mode: GitPushMode =
    input.mode === 'separate_project_repo' ? 'separate_project_repo' : 'directory_in_repo';

  const branch = validateBranch(input.branch || process.env.GITHUB_DEFAULT_BRANCH || 'main');

  // Determine target owner from request, env default, or authenticated token user
  const userRes = await githubApi<{ login?: string; message?: string }>(token, '/user');
  if (!userRes.ok || !userRes.data.login) {
    throw new Error(
      userRes.data?.message || 'Unable to authenticate with GitHub API using configured GITHUB_TOKEN.'
    );
  }
  const authenticatedLogin = userRes.data.login;

  const requestedOwner = String(
    input.owner || process.env.GITHUB_DEFAULT_OWNER || authenticatedLogin
  ).trim();
  if (!OWNER_RE.test(requestedOwner)) {
    throw new Error('Invalid GitHub owner/organization name.');
  }

  const defaultRepoForMode =
    mode === 'separate_project_repo'
      ? projectId
      : (process.env.GITHUB_DEFAULT_REPO || 'ai-ml-research-portfolio').trim();

  const requestedRepo = String(input.repo || defaultRepoForMode).trim();
  if (
    !REPO_RE.test(requestedRepo) ||
    requestedRepo === '.' ||
    requestedRepo === '..'
  ) {
    throw new Error('Invalid GitHub repository name.');
  }

  if (!Array.isArray(input.files) || input.files.length === 0) {
    throw new Error('Project file bundle cannot be empty.');
  }
  if (input.files.length > MAX_FILES_PER_PUSH) {
    throw new Error(`Too many files in push request (max ${MAX_FILES_PER_PUSH}).`);
  }

  const sanitizedFiles = input.files.map((file) => {
    const relPath = validateSafeRelativePath(file.path);
    const content = typeof file.content === 'string' ? file.content : String(file.content ?? '');
    if (Buffer.byteLength(content, 'utf8') > MAX_FILE_BYTES) {
      throw new Error(`File "${relPath}" exceeds maximum allowed size (${MAX_FILE_BYTES} bytes).`);
    }
    return {
      repoPath: `${projectId}/${relPath}`,
      content,
      executable: relPath.endsWith('.sh'),
    };
  });

  // Deduplicate paths (last write wins)
  const dedupedMap = new Map<string, { repoPath: string; content: string; executable: boolean }>();
  for (const f of sanitizedFiles) {
    dedupedMap.set(f.repoPath, f);
  }

  // Also include a directory-scoped GitHub Actions workflow at root so each <projectId>/ folder executes cleanly in CI
  const rootWorkflowYaml = [
    `name: CI — ${projectId}`,
    ``,
    `on:`,
    `  push:`,
    `    branches: [ ${branch} ]`,
    `    paths:`,
    `      - '${projectId}/**'`,
    `  pull_request:`,
    `    branches: [ ${branch} ]`,
    `    paths:`,
    `      - '${projectId}/**'`,
    `  workflow_dispatch:`,
    ``,
    `defaults:`,
    `  run:`,
    `    working-directory: ./${projectId}`,
    ``,
    `jobs:`,
    `  verify-project-directory:`,
    `    runs-on: ubuntu-latest`,
    `    steps:`,
    `      - uses: actions/checkout@v4`,
    `      - uses: actions/setup-python@v5`,
    `        with:`,
    `          python-version: '3.11'`,
    `      - name: Install & verify ${projectId}`,
    `        run: |`,
    `          python -m pip install --upgrade pip`,
    `          pip install -r requirements.txt httpx`,
    `          pytest -v tests/`,
    `          python src/main.py`,
    ``,
  ].join('\n');

  dedupedMap.set(`.github/workflows/${projectId}-ci.yml`, {
    repoPath: `.github/workflows/${projectId}-ci.yml`,
    content: rootWorkflowYaml,
    executable: false,
  });

  const filesToCommit = Array.from(dedupedMap.values());

  // 1. Check or create repository
  let createdRepository = false;
  const repoPathEncoded = `/repos/${encodeURIComponent(requestedOwner)}/${encodeURIComponent(requestedRepo)}`;
  let repoCheck = await githubApi<{ default_branch?: string; html_url?: string; message?: string }>(
    token,
    repoPathEncoded
  );

  if (!repoCheck.ok && repoCheck.status === 404) {
    if (input.createRepoIfMissing === false) {
      throw new Error(
        `Repository "${requestedOwner}/${requestedRepo}" does not exist and auto-creation is disabled.`
      );
    }

    const createPayload = {
      name: requestedRepo,
      description:
        mode === 'separate_project_repo'
          ? `${input.projectTitle || projectId} — Separate AI/ML Project Directory (${projectId}/)`
          : 'AI/ML Engineering Portfolio — One dedicated directory per project',
      private: Boolean(input.isPrivate),
      auto_init: true,
    };

    const createEndpoint =
      requestedOwner.toLowerCase() === authenticatedLogin.toLowerCase()
        ? '/user/repos'
        : `/orgs/${encodeURIComponent(requestedOwner)}/repos`;

    const createRes = await githubApi<{ default_branch?: string; html_url?: string; message?: string }>(
      token,
      createEndpoint,
      {
        method: 'POST',
        body: JSON.stringify(createPayload),
      }
    );

    if (!createRes.ok) {
      throw new Error(
        createRes.data?.message || `Failed to create repository "${requestedOwner}/${requestedRepo}".`
      );
    }

    createdRepository = true;
    repoCheck = createRes;
    await sleep(900);
  } else if (!repoCheck.ok) {
    throw new Error(
      repoCheck.data?.message || `Unable to access repository "${requestedOwner}/${requestedRepo}".`
    );
  }

  // 2. Resolve target branch head ref (create branch from default_branch or initialize empty repo if needed)
  const refEndpoint = `${repoPathEncoded}/git/ref/heads/${encodeURIComponent(branch)}`;
  let refRes = await githubApi<{ object?: { sha: string }; message?: string }>(token, refEndpoint);

  if (!refRes.ok && createdRepository) {
    for (let attempt = 0; attempt < 3; attempt++) {
      await sleep(700);
      refRes = await githubApi<{ object?: { sha: string }; message?: string }>(token, refEndpoint);
      if (refRes.ok) break;
    }
  }

  if (!refRes.ok) {
    const defaultBranch = repoCheck.data?.default_branch || 'main';
    if (branch !== defaultBranch) {
      const baseRefRes = await githubApi<{ object?: { sha: string } }>(
        token,
        `${repoPathEncoded}/git/ref/heads/${encodeURIComponent(defaultBranch)}`
      );
      if (baseRefRes.ok && baseRefRes.data.object?.sha) {
        const createRefRes = await githubApi<{ object?: { sha: string }; message?: string }>(
          token,
          `${repoPathEncoded}/git/refs`,
          {
            method: 'POST',
            body: JSON.stringify({
              ref: `refs/heads/${branch}`,
              sha: baseRefRes.data.object.sha,
            }),
          }
        );
        if (createRefRes.ok) {
          refRes = createRefRes;
        }
      }
    }
  }

  // Handle totally uninitialized/empty repository (0 commits yet)
  if (!refRes.ok && (refRes.status === 404 || refRes.status === 409)) {
    const initFile = filesToCommit.find((f) => f.repoPath.endsWith('/README.md')) || filesToCommit[0];
    const seedRes = await githubApi<{ commit?: { sha: string }; message?: string }>(
      token,
      `${repoPathEncoded}/contents/${initFile.repoPath.split('/').map(encodeURIComponent).join('/')}`,
      {
        method: 'PUT',
        body: JSON.stringify({
          message: `chore(${projectId}): initialize repository directory ${projectId}/`,
          content: Buffer.from(initFile.content, 'utf8').toString('base64'),
          branch,
        }),
      }
    );
    if (!seedRes.ok) {
      throw new Error(
        seedRes.data?.message || `Failed to initialize branch "${branch}" in ${requestedOwner}/${requestedRepo}.`
      );
    }
    refRes = await githubApi<{ object?: { sha: string }; message?: string }>(token, refEndpoint);
  }

  const headCommitSha = refRes.data?.object?.sha;
  if (!refRes.ok || !headCommitSha) {
    throw new Error(
      refRes.data?.message || `Failed to resolve Git branch "${branch}" on ${requestedOwner}/${requestedRepo}.`
    );
  }

  // 3. Read base commit and tree SHA
  const headCommitRes = await githubApi<{ tree?: { sha: string }; message?: string }>(
    token,
    `${repoPathEncoded}/git/commits/${headCommitSha}`
  );
  const baseTreeSha = headCommitRes.data?.tree?.sha;
  if (!headCommitRes.ok || !baseTreeSha) {
    throw new Error(headCommitRes.data?.message || 'Failed to read base Git commit tree.');
  }

  // 4. Create blobs in controlled batches of 6
  const treeEntries: Array<{
    path: string;
    mode: '100644' | '100755';
    type: 'blob';
    sha: string | null;
  }> = [];

  const BATCH_SIZE = 6;
  for (let i = 0; i < filesToCommit.length; i += BATCH_SIZE) {
    const batch = filesToCommit.slice(i, i + BATCH_SIZE);
    const createdBlobs = await Promise.all(
      batch.map(async (file) => {
        const blobRes = await githubApi<{ sha?: string; message?: string }>(
          token,
          `${repoPathEncoded}/git/blobs`,
          {
            method: 'POST',
            body: JSON.stringify({
              content: file.content,
              encoding: 'utf-8',
            }),
          }
        );
        if (!blobRes.ok || !blobRes.data.sha) {
          throw new Error(
            blobRes.data?.message || `Failed creating Git blob for ${file.repoPath}`
          );
        }
        return {
          path: file.repoPath,
          mode: (file.executable ? '100755' : '100644') as '100644' | '100755',
          type: 'blob' as const,
          sha: blobRes.data.sha,
        };
      })
    );
    treeEntries.push(...createdBlobs);
  }

  // Remove stale files previously inside <projectId>/ if replacing an older push of the same directory
  const existingTreeRes = await githubApi<{
    truncated?: boolean;
    tree?: Array<{ path: string; type: string; mode: string }>;
  }>(token, `${repoPathEncoded}/git/trees/${baseTreeSha}?recursive=1`);

  if (existingTreeRes.ok && !existingTreeRes.data.truncated && Array.isArray(existingTreeRes.data.tree)) {
    const prefix = `${projectId}/`;
    const incomingPaths = new Set(treeEntries.map((e) => e.path));
    for (const item of existingTreeRes.data.tree) {
      if (item.type === 'blob' && item.path.startsWith(prefix) && !incomingPaths.has(item.path)) {
        treeEntries.push({
          path: item.path,
          mode: '100644',
          type: 'blob',
          sha: null,
        });
      }
    }
  }

  // 5. Create new atomic Git tree with <projectId>/ directory
  const newTreeRes = await githubApi<{ sha?: string; message?: string }>(
    token,
    `${repoPathEncoded}/git/trees`,
    {
      method: 'POST',
      body: JSON.stringify({
        base_tree: baseTreeSha,
        tree: treeEntries,
      }),
    }
  );
  const newTreeSha = newTreeRes.data?.sha;
  if (!newTreeRes.ok || !newTreeSha) {
    throw new Error(newTreeRes.data?.message || 'Failed to construct Git tree.');
  }

  // 6. Create Git commit
  const commitMessage =
    String(input.commitMessage || '').trim().slice(0, 240) ||
    `feat(${projectId}): publish ${input.projectTitle || projectId} directory (docs, code & details)`;

  const newCommitRes = await githubApi<{ sha?: string; html_url?: string; message?: string }>(
    token,
    `${repoPathEncoded}/git/commits`,
    {
      method: 'POST',
      body: JSON.stringify({
        message: commitMessage,
        tree: newTreeSha,
        parents: [headCommitSha],
      }),
    }
  );
  const newCommitSha = newCommitRes.data?.sha;
  if (!newCommitRes.ok || !newCommitSha) {
    throw new Error(newCommitRes.data?.message || 'Failed to create Git commit.');
  }

  // 7. Fast-forward target branch ref
  const updateRefRes = await githubApi<{ object?: { sha: string }; message?: string }>(
    token,
    refEndpoint,
    {
      method: 'PATCH',
      body: JSON.stringify({
        sha: newCommitSha,
        force: false,
      }),
    }
  );
  if (!updateRefRes.ok) {
    throw new Error(
      updateRefRes.data?.message ||
        `Failed to update branch "${branch}" ref (branch may have diverged).`
    );
  }

  const repoUrl = `https://github.com/${requestedOwner}/${requestedRepo}`;
  return {
    success: true,
    owner: requestedOwner,
    repo: requestedRepo,
    branch,
    mode,
    directoryName: projectId,
    directoryUrl: `${repoUrl}/tree/${encodeURIComponent(branch)}/${encodeURIComponent(projectId)}`,
    repoUrl,
    commitSha: newCommitSha,
    commitUrl: `${repoUrl}/commit/${newCommitSha}`,
    filesCommitted: filesToCommit.length,
    createdRepository,
  };
}
