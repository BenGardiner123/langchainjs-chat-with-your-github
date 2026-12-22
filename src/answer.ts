import type { Document } from "@langchain/core/documents";
import { HumanMessage, SystemMessage, type BaseMessage } from "@langchain/core/messages";

const CHUNKS_PER_QUESTION = 8;

interface AnswerSources {
  paths: string[];
  store: { similaritySearch(query: string, k: number): Promise<Document[]> };
  model: { invoke(messages: BaseMessage[]): Promise<BaseMessage> };
}

export async function answerQuestion(question: string, { paths, store, model }: AnswerSources): Promise<string> {
  const chunks = await store.similaritySearch(question, CHUNKS_PER_QUESTION);
  const reply = await model.invoke(buildMessages(question, paths, chunks));
  return reply.text;
}

export function buildMessages(question: string, paths: string[], chunks: Document[]): BaseMessage[] {
  const excerpts = chunks.map((chunk) => `File: ${chunk.metadata.source}\n${chunk.pageContent}`);

  return [
    new SystemMessage(
      "You answer questions about a GitHub repository, using only the file list and excerpts provided. " +
        "If they don't contain the answer, say you don't know."
    ),
    // Search only finds a few excerpts, so the full file list is what lets the model answer "what's in this folder?".
    new HumanMessage(
      `All files:\n${paths.join("\n")}\n\nExcerpts:\n\n${excerpts.join("\n\n---\n\n")}\n\nQuestion: ${question}`
    ),
  ];
}
