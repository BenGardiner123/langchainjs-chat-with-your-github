import assert from "node:assert/strict";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test, type TestContext } from "node:test";
import { Embeddings } from "@langchain/core/embeddings";
import { openRepoIndex } from "./repo-index.ts";

// Counts letters, so similar text gets similar numbers without calling OpenAI.
class LetterEmbeddings extends Embeddings {
  constructor() {
    super({});
  }
  async embedQuery(text: string) {
    return [..."abcdefghijklmnopqrstuvwxyz"].map((c) => text.toLowerCase().split(c).length - 1);
  }
  async embedDocuments(texts: string[]) {
    return Promise.all(texts.map((text) => this.embedQuery(text)));
  }
}

async function setup(t: TestContext) {
  const dir = await mkdtemp(join(tmpdir(), "repo-index-"));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const loadFiles = t.mock.fn(async () => [
    { path: "src/zebra.ts", content: "zzzz zebra zzzz" },
    { path: "README.md", content: "hello there" },
    { path: "empty.txt", content: "" },
  ]);
  return { cacheFile: join(dir, "nested", "index.json"), key: "ben/demo#main", embeddings: new LetterEmbeddings(), loadFiles };
}

test("search results remember which file they came from", async (t) => {
  const { store, paths } = await openRepoIndex(await setup(t));

  const [best] = await store.similaritySearch("zzzz", 1);
  assert.equal(best?.metadata.source, "src/zebra.ts");
  assert.deepEqual(paths, ["src/zebra.ts", "README.md", "empty.txt"]);
});

test("the second run uses the saved index instead of loading again", async (t) => {
  const options = await setup(t);
  await openRepoIndex(options);
  const { store, paths } = await openRepoIndex(options);

  assert.equal(options.loadFiles.mock.callCount(), 1);
  assert.equal((await store.similaritySearch("zzzz", 1))[0]?.metadata.source, "src/zebra.ts");
  assert.equal(paths.length, 3);
});

test("rebuilds when the saved index is for something else", async (t) => {
  const options = await setup(t);
  await openRepoIndex(options);
  await openRepoIndex({ ...options, key: "ben/other#main" });

  assert.equal(options.loadFiles.mock.callCount(), 2);
  assert.equal(JSON.parse(await readFile(options.cacheFile, "utf8")).key, "ben/other#main");
});

test("a damaged index file gives an error that says how to fix it", async (t) => {
  const options = await setup(t);
  await openRepoIndex(options);
  await writeFile(options.cacheFile, "{ half a fi");

  await assert.rejects(openRepoIndex(options), /Delete .*index\.json/);
});

test("does not save an index when there is nothing to search", async (t) => {
  const options = { ...(await setup(t)), loadFiles: async () => [] };

  await assert.rejects(openRepoIndex(options), /No text files/);
  await assert.rejects(readFile(options.cacheFile), { code: "ENOENT" });
});
