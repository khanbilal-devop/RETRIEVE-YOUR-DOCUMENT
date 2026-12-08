# The judge's instructions

The judge was Claude Sonnet, run as one Claude Code agent per batch (5 agents per round).
Each agent got the text below, with its two file paths and the line count of its batch filled in.
Both rounds used the same text. Nothing told the judge which system found which chunk.

---

You are a relevance judge for a retrieval benchmark. Work only from one file:

`<path of roundN/batch_B.txt>`

Read the whole file (use offset/limit to read it in parts if needed; it is about `<number of lines>` lines). Do not open any other file in that folder.

The file lists questions. For each question it gives the question, its EXPECTED PASSAGES ([P1], [P2], ... — the benchmark's supporting facts, i.e. what a good search should find), and CHUNKS TO JUDGE (c1, c2, ...). The chunks were retrieved by several search systems and shuffled; you are not told which system found which chunk.

For every chunk decide true or false: does the chunk contain the information of at least one expected passage — all of it or a substantial part of it?
- Judge by meaning, not wording. Expected passages are often reworded or summarised, so a chunk stating the same facts in different words is relevant.
- A chunk that is only on the same general topic, or is about a different item (another course, another branch region, another product model, another company), is not relevant.
- If an expected passage is a list or table that is split across several chunks, every chunk holding a substantial part of it is relevant.
- If an expected passage says a detail is not in the documents (for example "The markdown does not specify ...") but also gives or points to some content, a chunk with that content is relevant. If it points to no content at all, mark a chunk relevant only if it covers exactly the subject the passage talks about.
- A chunk holding only a heading or a short introduction is relevant only if an expected passage is essentially that heading or introduction.
- Judge each chunk on its own. Several chunks can be relevant, or none.

Write your labels to this file:
`<path of roundN/labels_B.json>`

Exact shape: {"q0123": {"c1": true, "c2": false, ...}, "q0456": {...}, ...} — every question in the batch, and every chunk id of that question, each with true or false. Then check the file parses with: python3 -m json.tool <that file> > /dev/null

Reply with one line only: number of questions judged, number of chunks judged, number marked true.
