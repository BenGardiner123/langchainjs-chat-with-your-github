import { mkdir, readFile, rename, writeFile } from "node:fs/promises";
import { dirname } from "node:path";
import { MemoryVectorStore } from "@langchain/classic/vectorstores/memory";
import type { EmbeddingsInterface } from "@langchain/core/embeddings";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import type { RepoFile } from "./github.ts";

interface SavedIndex {
  key: string;
  paths: string[];
  vectors: MemoryVectorStore["memoryVectors"];
}

interface RepoIndexOptions {
  cacheFile: string;
  /** Names what the index was built from. A saved index with a different key is rebuilt. */
  key: string;
  embeddings: EmbeddingsInterface;
  loadFiles: () => Promise<RepoFile[]>;
}

export interface RepoIndex {
  store: MemoryVectorStore;
  paths: string[];
}

/** Opens the saved index, or builds and saves one, because building costs OpenAI credit every time. */
export async function openRepoIndex(options: RepoIndexOptions): Promise<RepoIndex> {
  const { cacheFile, key, embeddings, loadFiles } = options;
  const store = new MemoryVectorStore(embeddings);

  const saved = await readSavedIndex(cacheFile);
  if (saved?.key === key) {
    store.memoryVectors = saved.vectors;
    return { store, paths: saved.paths };
  }

  const files = await loadFiles();
  const splitter = new RecursiveCharacterTextSplitter({ chunkSize: 1000, chunkOverlap: 200 });
  const chunks = await splitter.createDocuments(
    files.map((file) => file.content),
    files.map((file) => ({ source: file.path }))
  );
  if (chunks.length === 0) {
    throw new Error("No text files were found in the repository.");
  }
  await store.addDocuments(chunks);

  const paths = files.map((file) => file.path);
  await saveIndex(cacheFile, { key, paths, vectors: store.memoryVectors });
  return { store, paths };
}

async function readSavedIndex(cacheFile: string): Promise<SavedIndex | undefined> {
  let json: string;
  try {
    json = await readFile(cacheFile, "utf8");
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return undefined;
    throw error;
  }

  try {
    return JSON.parse(json) as SavedIndex;
  } catch (cause) {
    throw new Error(`The saved index is damaged. Delete ${cacheFile} and run again.`, { cause });
  }
}

async function saveIndex(cacheFile: string, index: SavedIndex): Promise<void> {
  await mkdir(dirname(cacheFile), { recursive: true });
  // Write to a second file and swap it in, so stopping halfway can't leave a broken index behind.
  const temporaryFile = `${cacheFile}.tmp`;
  await writeFile(temporaryFile, JSON.stringify(index));
  await rename(temporaryFile, cacheFile);
}
