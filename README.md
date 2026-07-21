# transcript-rag — a Level 0 RAG demo

A ~150-line script that answers questions about ONE YouTube video, grounded
in that video's transcript. Read [`ask.py`](ask.py) top to bottom — every line
of RAG is there, no library hiding it.

**The whole thing is:**

```
transcript  →  chunks  →  embeddings  →  cosine similarity  →  Claude
```

## Setup (one time, ~2 min)

```bash
cd /Users/one/projects/transcript-rag
python3 -m venv .venv
source .venv/bin/activate

# Reuse your MCP transcript extractor as a library (editable install).
pip install -e /Users/one/projects/youtube-transcript-mcp

# The three new dependencies RAG actually adds.
pip install sentence-transformers numpy anthropic

export ANTHROPIC_API_KEY=sk-ant-...   # your key
```

## Run

```bash
python ask.py "what is this video about?"
```

You'll see each RAG step print as it happens (fetch → chunk → embed →
retrieve → answer), then the answer with clickable YouTube timestamp links.

## Things to try (this IS the learning)

- Ask a question the video **doesn't** cover — Claude should say
  *"I don't know — the video doesn't cover that."* That's the guardrail
  working.
- Change `CHUNK_SIZE` from 5 to 15. Re-run. Notice the citations get less
  precise but the answers can be more complete. That tradeoff IS
  the interesting part of RAG.
- Change `TOP_K` from 3 to 1. Notice how the answer suffers when only one
  chunk is available.
- Swap the video ID at the bottom of `ask.py` to one of your own videos.

## What's here vs. what's not

- **Here:** one video, in memory, numpy dot product for search.
- **Not here (yet):** many videos, a real vector store, persistence,
  eval metrics, a web UI. Those are Level 1+ — after Level 0 clicks.
