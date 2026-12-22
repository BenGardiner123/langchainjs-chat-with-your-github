import assert from "node:assert/strict";
import { test, type TestContext } from "node:test";
import { loadRepoFiles } from "./github.ts";

const repo = { owner: "ben", name: "demo", branch: "feature/x" };

function mockGithub(t: TestContext, tree: object, blobs: Record<string, string | Uint8Array<ArrayBuffer>> = {}) {
  return t.mock.method(globalThis, "fetch", async (input: string | URL | Request) => {
    const url = String(input);
    if (url.includes("/git/trees/")) return Response.json(tree);
    const sha = url.split("/").at(-1)!;
    return new Response(blobs[sha]);
  });
}

const blob = (path: string, sha: string) => ({ path, sha, type: "blob" });

test("loads every text file with its path", async (t) => {
  mockGithub(
    t,
    { truncated: false, tree: [{ path: "src", sha: "t", type: "tree" }, blob("README.md", "a"), blob("src/app.ts", "b")] },
    { a: "# Hi", b: "run();" }
  );

  assert.deepEqual(await loadRepoFiles(repo), [
    { path: "README.md", content: "# Hi" },
    { path: "src/app.ts", content: "run();" },
  ]);
});

test("skips binary files and lock files", async (t) => {
  mockGithub(
    t,
    { truncated: false, tree: [blob("logo.png", "a"), blob("web/package-lock.json", "b"), blob("ok.txt", "c")] },
    { a: new Uint8Array([137, 80, 0, 1]), b: "{}", c: "ok" }
  );

  assert.deepEqual(await loadRepoFiles(repo), [{ path: "ok.txt", content: "ok" }]);
});

test("keeps file order when there are more files than one batch", async (t) => {
  const names = Array.from({ length: 25 }, (_, i) => `f${i}`);
  mockGithub(
    t,
    { truncated: false, tree: names.map((n) => blob(n, n)) },
    Object.fromEntries(names.map((n) => [n, n]))
  );

  assert.deepEqual((await loadRepoFiles(repo)).map((f) => f.path), names);
});

test("escapes the branch name and sends the token only when there is one", async (t) => {
  const fetchMock = mockGithub(t, { truncated: false, tree: [] });

  await loadRepoFiles(repo, "secret");
  await loadRepoFiles(repo);

  const [withToken, withoutToken] = fetchMock.mock.calls.map((c) => c.arguments as unknown as [string, RequestInit]);
  assert.match(withToken![0], /\/repos\/ben\/demo\/git\/trees\/feature%2Fx\?recursive=1$/);
  assert.equal(new Headers(withToken![1].headers).get("authorization"), "Bearer secret");
  assert.equal(new Headers(withoutToken![1].headers).get("authorization"), null);
});

test("fails with the status when GitHub refuses the request", async (t) => {
  t.mock.method(globalThis, "fetch", async () => new Response("no", { status: 403, statusText: "Forbidden" }));

  await assert.rejects(loadRepoFiles(repo), /403 Forbidden.*GITHUB_ACCESS_TOKEN/s);
});

test("fails when GitHub only returns part of the file list", async (t) => {
  mockGithub(t, { truncated: true, tree: [] });

  await assert.rejects(loadRepoFiles(repo), /too large/);
});
