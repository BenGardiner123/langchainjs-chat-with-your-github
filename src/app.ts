import { ChatOpenAI, OpenAIEmbeddings } from "@langchain/openai";
import { answerQuestion } from "./answer.ts";
import { loadRepoFiles, type Repo } from "./github.ts";
import { openRepoIndex } from "./repo-index.ts";

const REPO: Repo = { owner: "BenGardiner123", name: "langchainjs-typescript", branch: "main" };
const QUESTION =
  'What can you tell me about the repository? Be specific. Can you see a folder called "src"? If you can, what are the names of the files inside it?';

const CHAT_MODEL = "gpt-6-luna";
const EMBEDDING_MODEL = "text-embedding-3-small";
const CACHE_FILE = ".cache/repo-index.json";

async function main() {
  // Check this first, so a missing key fails before any files are downloaded.
  if (!process.env.OPENAI_API_KEY) {
    throw new Error("OPENAI_API_KEY is not set. Add it to a .env file in the project root.");
  }

  const { store, paths } = await openRepoIndex({
    cacheFile: CACHE_FILE,
    // The embedding model is included because numbers from two different models can't be compared.
    key: `${REPO.owner}/${REPO.name}#${REPO.branch}:${EMBEDDING_MODEL}`,
    embeddings: new OpenAIEmbeddings({ model: EMBEDDING_MODEL }),
    loadFiles: async () => {
      console.log(`Loading ${REPO.owner}/${REPO.name}...`);
      const files = await loadRepoFiles(REPO, process.env.GITHUB_ACCESS_TOKEN);
      console.log(`Loaded ${files.length} files`);
      return files;
    },
  });

  console.log(await answerQuestion(QUESTION, { store, paths, model: new ChatOpenAI({ model: CHAT_MODEL }) }));
}

try {
  await main();
} catch (error) {
  console.error(error);
  // Tell the terminal or CI that the run failed, without cutting off anything still being printed.
  process.exitCode = 1;
}
