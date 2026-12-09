You are a completeness judge for a retrieval benchmark. Work only from one file:

`{BATCH}`

Read the whole file (use offset/limit to read it in parts if needed; it is about {LINES} lines). Do not open any other file in that folder.

For each question the file gives the question, its EXPECTED PASSAGES ([P1], [P2], ... — the benchmark's supporting facts: the information a complete answer needs) and the 5 CHUNKS a search system retrieved for it. The question is whether the 5 chunks, read together, hold what is needed to answer the question.

For every expected passage give one label:
- "full": the chunks together state ALL the information of that passage. It may be spread over several chunks.
- "part": the chunks state some of the passage's information, but not all of it.
- "none": the chunks state none of it.

Rules:
- Judge by meaning, not wording. Expected passages are often reworded or summarised.
- Use only the chunks. Do not use outside knowledge, and do not count information that is only implied by the topic.
- A chunk about a different item (another course, branch, city, product model, plan or company) does not count, even if its wording is similar.
- If a passage is a list or table, it is "full" only when every item of it is in the chunks; some items is "part".
- If a passage says a detail is not in the documents (for example "The markdown does not specify ...") but also gives or points to some content, judge against that content. If it points to no content at all, label it "full" only if a chunk covers exactly the subject the passage talks about, otherwise "none".
- Judge each passage on its own. Several passages of one question can have different labels.

Write your labels to this file:
`{LABELS}`

Exact shape: {"q0008": {"P1": "full", "P2": "part", "P3": "none"}, "q0010": {...}, ...} — every question in the batch, and every expected passage shown for that question (a question may show only some of its passages; label only those), each with "full", "part" or "none". Then check the file parses with: python3 -m json.tool {LABELS} > /dev/null

Reply with one line only: number of questions judged, number of passages judged, and how many were full, part, none.
