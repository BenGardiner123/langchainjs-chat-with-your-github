export interface Repo {
  owner: string;
  name: string;
  branch: string;
}

export interface RepoFile {
  path: string;
  content: string;
}

interface GitTree {
  truncated: boolean;
  tree: { path: string; type: string; sha: string }[];
}

// Lock files are huge and machine-written, so they cost money and crowd out real code in searches.
const LOCK_FILES = new Set(["package-lock.json", "yarn.lock", "pnpm-lock.yaml"]);

// GitHub blocks clients that open too many connections at once.
const BATCH_SIZE = 10;

export async function loadRepoFiles(repo: Repo, token?: string): Promise<RepoFile[]> {
  const api = `https://api.github.com/repos/${repo.owner}/${repo.name}/git`;

  const treeResponse = await githubGet(
    `${api}/trees/${encodeURIComponent(repo.branch)}?recursive=1`,
    "application/vnd.github+json",
    token
  );
  const { tree, truncated } = (await treeResponse.json()) as GitTree;
  if (truncated) {
    throw new Error(`${repo.owner}/${repo.name} is too large: GitHub only returned part of its file list.`);
  }

  const blobs = tree.filter(
    ({ path, type }) => type === "blob" && !LOCK_FILES.has(path.split("/").at(-1) ?? path)
  );

  const files: RepoFile[] = [];
  for (let i = 0; i < blobs.length; i += BATCH_SIZE) {
    const batch = await Promise.all(
      blobs.slice(i, i + BATCH_SIZE).map(async ({ path, sha }) => {
        const response = await githubGet(`${api}/blobs/${sha}`, "application/vnd.github.raw+json", token);
        return { path, content: await response.text() };
      })
    );
    // Text files never contain a null character, but images and other binaries nearly always do.
    files.push(...batch.filter(({ content }) => !content.includes("\0")));
  }
  return files;
}

async function githubGet(url: string, accept: string, token?: string): Promise<Response> {
  const response = await fetch(url, {
    headers: { Accept: accept, ...(token && { Authorization: `Bearer ${token}` }) },
  });
  if (!response.ok) {
    throw new Error(
      `GitHub returned ${response.status} ${response.statusText} for ${url}. ` +
        "Check the repository and branch names, and that GITHUB_ACCESS_TOKEN is valid. " +
        "Without a token, GitHub hides private repositories and allows very few requests per hour."
    );
  }
  return response;
}
