import assert from "node:assert/strict";
import { test } from "node:test";
import { Document } from "@langchain/core/documents";
import { AIMessage } from "@langchain/core/messages";
import { buildMessages, answerQuestion } from "./answer.ts";

const chunks = [new Document({ pageContent: "const x = { a: 1 };", metadata: { source: "src/app.ts" } })];

test("the prompt has the question, every file path and the labelled code", () => {
  const text = JSON.stringify(buildMessages("What is x?", ["src/app.ts", "LICENSE"], chunks));

  for (const expected of ["What is x?", "LICENSE", "File: src/app.ts", "const x = { a: 1 };"]) {
    assert.ok(text.includes(expected), `missing: ${expected}`);
  }
});

test("returns the model's reply as text", async () => {
  const reply = await answerQuestion("What is x?", {
    paths: ["src/app.ts"],
    store: { similaritySearch: async () => chunks },
    model: { invoke: async () => new AIMessage("x is an object") },
  });

  assert.equal(reply, "x is an object");
});
