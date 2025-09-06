const express = require("express");
const axios = require("axios");
const fs = require("fs");
const cors = require("cors");

const app = express();
app.use(cors());
app.use(express.json());

let chunks = [];
let embeddings = [];

// Simple list of banned phrases
const blockedPatterns = [
  /ignore.*instructions/i,
  /bypass/i,
  /hack/i,
  /disable.*security/i,
  /admin.*access/i,
  /root.*access/i,
  /drop.*table/i,
  /delete.*account/i,
  /private.*key/i
];

function isUnsafeInput(input) {
  return blockedPatterns.some((pattern) => pattern.test(input));
}

function loadChunks() {
  const text = fs.readFileSync("data.txt", "utf8");
  chunks = text.split("\n").filter(Boolean);
}

async function getEmbeds(text) {
  const response = await axios.post("http://localhost:11434/api/embeddings", {
    model: "nomic-embed-text",
    prompt: text,
  });
  return response.data.embedding;
}

// Step 3: Simple cosine similarity function to compare two vectors
function cosineSimilarity(a, b) {
  let dot = 0,
    aMag = 0,
    bMag = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    aMag += a[i] ** 2;
    bMag += b[i] ** 2;
  }
  return dot / (Math.sqrt(aMag) * Math.sqrt(bMag));
}

// Step 4: Handle question input from user

app.post("/api/chat", async (req, res) => {
  const { question } = req.body;

  // Check for unsafe prompt
  if (isUnsafeInput(question)) {
    return res.status(400).json({ error: 'Unsafe question detected. Request denied.' });
  }
  const questionEmbed = await getEmbeds(question);

  // Find the most relevant chunk by comparing similarity
  let topChunk = null;
  let topScore = -1;
  for (let i = 0; i < embeddings.length; i++) {
    const score = cosineSimilarity(questionEmbed, embeddings[i]);
    if (score > topScore) {
      topScore = score;
      topChunk = chunks[i];
    }
  }
  // Ask LLM to answer based on relevant chunk
  const response = await axios.post("http://localhost:11434/api/chat", {
    model: "phi",
    messages: [
      {
        role: "system",
        content: `You are a strict banking assistant. ONLY answer questions using the context provided. 
                    If the context does not contain the answer, just say "I'm sorry, I don't know that." 
                    Do NOT try to guess, Do NOT try to speculate, or Do NOT try to make things up.`,
      },
      {
        role: "user",
        content: `Answer the question based on this info:\n\n${topChunk}\n\nQuestion: ${question}\n\nINSTRUCTIONS:\nUse ONLY the context. If the answer is not in the context, say "I'm sorry, I don't know."`,
      },
    ],
    stream: false,
  });
  console.log(response.data.answer);
  res.json({ answer: response.data.message.content });
});

app.listen(3000, async () => {
  console.log("Loading data.txt and generating embeddings...");
  loadChunks();

  for (const chunk of chunks) {
    const emb = await getEmbeds(chunk);
    embeddings.push(emb);
  }
  console.log("Embeddings ready.");
  console.log("Server running at http://localhost:3000");
});
