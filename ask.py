"""
Level 0 RAG — ask a question, get an answer grounded in one YouTube video.

Read this file top-to-bottom. Every step of "RAG" is here as a numbered section.
Nothing is hidden inside a library. No database. No vectors on disk. Just:

    transcript  ->  chunks  ->  embeddings  ->  similarity search  ->  Claude

Run:
    python ask.py "your question here"

By default it uses the video ID at the bottom of the file. Change it to any of
your own dev-velocity-lab videos.
"""

import os
import sys

import numpy as np
from anthropic import Anthropic
from sentence_transformers import SentenceTransformer

# We import your ALREADY-BUILT transcript extractor. This is the ONE thing
# RAG doesn't teach you — you already solved it in the MCP server.
from youtube_transcript_mcp.transcript import get_transcript


# ---------------------------------------------------------------------------
# STEP 1 — CHUNK the transcript
# ---------------------------------------------------------------------------
# The transcript comes back as many tiny segments (~2-5 seconds each). Too small
# for retrieval — no single segment has enough context to answer anything.
# So we glue N adjacent segments together into one "chunk". Each chunk keeps
# its FIRST segment's start time — that's what we'll cite later.
#
# Bigger chunks = more context per chunk, but sloppier citations.
# Smaller chunks = tighter citations, but each chunk knows less.
# 5 is a fine starting number. Change it and rerun to see what happens.

CHUNK_SIZE = 5

def chunk_transcript(segments):
    chunks = []
    for i in range(0, len(segments), CHUNK_SIZE):
        window = segments[i : i + CHUNK_SIZE]
        chunks.append({
            "text": " ".join(s.text for s in window),
            "start": window[0].start,        # seconds, for the citation link
            "timestamp": window[0].to_dict()["timestamp"],  # human "1:23"
        })
    return chunks


# ---------------------------------------------------------------------------
# STEP 2 — EMBED each chunk
# ---------------------------------------------------------------------------
# An "embedding" is a list of ~384 numbers that represents the *meaning* of
# a piece of text. Two texts about the same topic land close in this number
# space, even if they use different words. That's the entire trick behind
# semantic search.
#
# We load a small local model (~90 MB, runs on CPU, no API key). First run
# downloads it once, then it's cached.

def embed(model, texts):
    # Returns a numpy array of shape (len(texts), 384).
    return model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)


# ---------------------------------------------------------------------------
# STEP 3 — RETRIEVE the top-K most relevant chunks
# ---------------------------------------------------------------------------
# We embed the QUESTION using the same model, then compute the cosine
# similarity between the question vector and every chunk vector.
# Because we normalized the embeddings above, cosine similarity is just a
# dot product. Bigger score = more similar.
#
# We sort, take the top K. This is what a "vector database" does — but we're
# doing it in 3 lines of numpy so you can see there's no magic.

TOP_K = 3

def retrieve(query_vec, chunk_vecs, chunks):
    scores = chunk_vecs @ query_vec           # dot product = similarity
    top_indices = np.argsort(scores)[::-1][:TOP_K]
    return [(chunks[i], float(scores[i])) for i in top_indices]


# ---------------------------------------------------------------------------
# STEP 4 — GENERATE an answer, grounded in the retrieved chunks
# ---------------------------------------------------------------------------
# We DO NOT let Claude answer from its own knowledge. We only pass it the
# retrieved chunks and tell it to answer strictly from those, cite the
# timestamp, and say "I don't know" if the chunks don't cover it.
# That instruction is the "guardrail" and the "citation" that JDs keep asking
# about. Read the SYSTEM prompt carefully — that's where RAG's honesty lives.

SYSTEM_PROMPT = """You answer questions about a YouTube video, using ONLY the
transcript excerpts provided below. Rules:

1. If the answer is in the excerpts, answer clearly and briefly.
2. Cite the timestamp of every claim, like [1:23].
3. If the excerpts do NOT contain the answer, say exactly:
   "I don't know — the video doesn't cover that."
   Do not use outside knowledge.
"""

def answer(client, question, retrieved):
    context = "\n\n".join(
        f"[{c['timestamp']}] {c['text']}" for c, _ in retrieved
    )
    user_message = f"Excerpts from the video:\n\n{context}\n\nQuestion: {question}"

    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=500,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )
    return response.content[0].text


# ---------------------------------------------------------------------------
# MAIN — glue it all together
# ---------------------------------------------------------------------------

def main(video_id, question):
    print(f"\n>>> Question: {question}\n")

    print("1. Fetching transcript (reuses your MCP code)...")
    result = get_transcript(video_id)
    print(f"   Got {len(result.segments)} segments from '{result.source}'.")

    print(f"2. Chunking into groups of {CHUNK_SIZE} segments...")
    chunks = chunk_transcript(result.segments)
    print(f"   {len(chunks)} chunks.")

    print("3. Loading embedding model + embedding chunks...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    chunk_vecs = embed(model, [c["text"] for c in chunks])

    print("4. Embedding the question and retrieving top-K chunks...")
    query_vec = embed(model, [question])[0]
    retrieved = retrieve(query_vec, chunk_vecs, chunks)
    print(f"   Top {TOP_K} chunks (by similarity):")
    for c, score in retrieved:
        preview = c["text"][:80].replace("\n", " ")
        print(f"     [{c['timestamp']}]  score={score:.3f}  {preview}...")

    print("\n5. Asking Claude to answer, grounded in those chunks...\n")
    print("-" * 60)
    print(answer(Anthropic(), question, retrieved))
    print("-" * 60)

    print("\nCitation links you can click:")
    for c, _ in retrieved:
        print(f"  https://www.youtube.com/watch?v={video_id}&t={int(c['start'])}s")


if __name__ == "__main__":
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("Set ANTHROPIC_API_KEY in your environment first.")

    # Change this to any of your dev-velocity-lab video IDs to try it.
    DEFAULT_VIDEO_ID = "jJ9PFsa_jEQ"   # dev-velocity-lab video

    q = " ".join(sys.argv[1:]) or "What is this video about?"
    main(DEFAULT_VIDEO_ID, q)
