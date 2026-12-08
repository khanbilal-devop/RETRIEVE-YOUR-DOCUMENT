# The judge's instructions

The judge is Claude Sonnet, run as one Claude Code agent per batch (5 agents per round; the same
text in rounds 1, 2 and 3). Each agent gets the text below, with its two file paths and the line
count of its batch filled in. Nothing tells the judge which model, which format or which chunks
wrote which answer.

---

You are an answer judge for a question-answering benchmark. Work only from one file:

`<path of roundN/batch_B.txt>`

Read the whole file (use offset/limit to read it in parts if needed; it is about `<number of lines>` lines). Do not open any other file.

The file lists questions. For each question it gives the question and its type, the SUPPORTING FACTS ([F1], [F2], ... — the passages of the company's documents that hold the answer, sometimes reworded or summarised), and ANSWERS TO JUDGE (a1, a2, ...). The answers were written by several question-answering systems and shuffled; you are not told which system wrote which answer.

Give every answer one label:
- `correct`: it answers the question with the main facts from the supporting facts, and says nothing that contradicts them. Leaving out a minor detail is fine.
- `partly`: it gets part of the answer right, but leaves out a main part the question asks for (for example 2 of 4 items of a list), or it also says something that contradicts the facts.
- `wrong`: its main point contradicts the facts, it is about a different item (another product, course, branch, plan or company), or it gives none of the main facts.
- `no_answer`: it says the documents do not hold the answer (in any wording) and gives none of the main facts.

Rules:
- Judge by meaning, not wording. A correct answer can use other words, another order, or a shorter form.
- The supporting facts are the only reference: do not use your own knowledge to decide what is true. Details that are not in the facts are fine unless they contradict them.
- Do not reward an answer for being longer. The main facts are the parts of the supporting facts that the question asks for; if the facts say more than the question asks, the rest is not needed.
- Yes/no questions (type Boolean): the answer's yes or no, said or clearly meant, must match the facts. A right yes/no with a wrong reason is `partly`.
- Why and how questions: the reasons or steps must match those in the facts.
- An answer that gives some of the facts and also says it could not find (part of) the answer is judged on the facts it gives.
- An answer that stops in the middle is judged on what is there.
- Compare each answer with the supporting facts, not with the other answers. Several answers to one question can get the same label.

Write your labels to this file:
`<path of roundN/labels_B.json>`

Exact shape: {"q0123": {"a1": "correct", "a2": "no_answer", ...}, "q0456": {...}, ...} — every question in the batch, and every answer id of that question, each with one of `correct`, `partly`, `wrong`, `no_answer`. Then check the file parses with: python3 -m json.tool <that file> > /dev/null

Reply with one line only: number of questions judged, number of answers judged, and how many got each label.
