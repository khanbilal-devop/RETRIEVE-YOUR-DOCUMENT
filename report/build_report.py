# Builds report/report.html (colourful, short version) from the numbers in the README.
rows = [
    ("Qwen3-32B-FP8", 78.0, 60.6, 86.5, 87.0),
    ("Qwen3-30B-A3B (mixture of experts)", 78.0, 61.0, 86.3, 86.8),
    ("Qwen3-8B", 77.9, 61.5, 86.3, 85.9),
    ("Qwen3-32B", 77.8, 60.5, 86.1, 86.7),
    ("Mistral-Small-3.2-24B", 75.8, 58.2, 84.5, 84.8),
    ("Qwen2.5-32B", 72.8, 54.2, 81.5, 82.6),
    ("Qwen2.5-7B", 69.8, 53.3, 78.2, 77.8),
]

def heat(v):
    # blue heat: 50 -> very light, 90 -> strong
    t = max(0.0, min(1.0, (v - 50) / 40))
    r = int(235 - 175 * t); g = int(242 - 130 * t); b = int(252 - 50 * t)
    color = "#fff" if t > 0.6 else "#111"
    return f"background:rgb({r},{g},{b});color:{color}"

score_rows = ""
for name, *vals in rows:
    cells = "".join(f'<td style="{heat(v)}">{v:.1f}</td>' for v in vals)
    score_rows += f'<tr><td class="l">{name}</td>{cells}</tr>'

html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Retrieve Your Document: what changes the answers in a RAG system</title>
<style>
  @page {{ size: Letter; margin: 0.5in 0.6in; }}
  :root {{ --navy:#1F3A5F; --blue:#1F3A5F; --gold:#1F3A5F; --teal:#1F3A5F; --purple:#1F3A5F; --orange:#1F3A5F; --red:#1F3A5F; --green:#1F3A5F; --soft:#F3F5F8; }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: Georgia, "Times New Roman", serif; font-size: 9.6pt; line-height: 1.32; color:#1b1f2a; margin:0; }}
  .page {{ page-break-after: always; }}
  .page:last-child {{ page-break-after: auto; }}
  .band {{ background: var(--navy); color:#fff; padding: 16pt 18pt 12pt 18pt; border-radius: 2pt; border-bottom: 0; }}
  .band h1 {{ margin:0; font-size: 25pt; letter-spacing: -0.3pt; }}
  .band .sub {{ font-size: 11.5pt; color:#cfd8ee; margin: 2pt 0 8pt 0; }}
  .band .who {{ font-size: 9.8pt; }}
  .band a {{ color: #fff; text-decoration:none; }}
  h2 {{ font-size: 13.5pt; color: var(--navy); margin: 13pt 0 5pt 0; border-bottom: 1pt solid var(--navy); padding-bottom: 2pt; }}
  h2 .n {{ color: var(--navy); margin-right: 5pt; font-weight:700; }}
  h3 {{ font-size: 10.5pt; color: var(--blue); margin: 9pt 0 3pt 0; }}
  p {{ margin: 0 0 5pt 0; }}
  .row {{ display:flex; gap: 8pt; margin-bottom: 6pt; }}
  .lab {{ flex: 0 0 62pt; font-weight:700; color:#fff; border-radius: 2pt; padding: 4pt 6pt; font-size: 9pt; text-align:center; align-self: flex-start; }}
  .txt {{ flex:1; }}
  .tiles {{ display:flex; gap: 8pt; margin: 8pt 0; }}
  .tile {{ flex:1; border-radius: 2pt; background:var(--navy);  padding: 8pt 8pt; color:#fff; }}
  .tile .big {{ font-size: 21pt; font-weight:800; line-height:1.05; }}
  .tile .small {{ color:#fff; font-size: 8.6pt; margin-top: 3pt; opacity:.95; }}
  .callout {{ background: var(--soft); border-left: 5pt solid var(--gold); padding: 6pt 9pt; border-radius: 3pt; font-size: 10.3pt; margin: 6pt 0; }}
  .grid {{ display:grid; grid-template-columns: repeat(3, 1fr); gap: 6pt; margin: 6pt 0; }}
  .chip {{ border-radius: 2pt; padding: 6pt 7pt; background: var(--soft); border-top: 3.5pt solid var(--blue); font-size: 8.6pt; line-height:1.25; }}
  .chip b {{ display:block; color: var(--navy); font-size: 9.4pt; margin-bottom: 1pt; }}
  .chip .no {{ color:#fff; background: var(--navy); border-radius: 50%; display:inline-block; width: 13pt; height:13pt; text-align:center; line-height:13pt; font-size: 8pt; margin-right: 3pt; }}
  .types {{ display:flex; gap: 6pt; margin: 4pt 0; font-size: 8.8pt; }}
  .types div {{ flex:1; border-radius: 2pt; padding: 4pt 7pt; color:#fff; }}
  figure {{ margin: 4pt 0; text-align:center; }}
  figure img {{ width: 100%; max-height: 230pt; object-fit: contain; }}
  figcaption {{ font-size: 8pt; color:#5a6275; font-style: italic; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 9pt; }}
  th {{ background: var(--navy); color:#fff; padding: 3pt 6pt; }}
  td {{ padding: 2.5pt 6pt; text-align:center; border: 0.6pt solid #fff; }}
  td.l, th.l {{ text-align:left; }}
  .cmp td {{ background: var(--soft); }}
  .cards {{ display:flex; gap: 7pt; margin: 6pt 0; }}
  .card {{ flex:1; border-radius: 2pt; padding: 7pt 8pt; background: var(--soft); border-top: 4pt solid var(--blue); font-size: 8.9pt; }}
  .card b.t {{ display:block; color: var(--navy); font-size: 9.6pt; margin-bottom: 2pt; }}
  .card .num {{ font-size: 15pt; font-weight:800; display:block; }}
  .refs {{ columns: 2; column-gap: 14pt; font-size: 7.4pt; line-height: 1.22; }}
  .refs p {{ margin: 0 0 2pt 0; padding-left: 11pt; text-indent: -11pt; break-inside: avoid; }}
  .todo {{ background:var(--soft); border-left: 4pt solid var(--navy); padding: 6pt 9pt; border-radius: 3pt; }}
  .small {{ font-size: 8.4pt; color:#4a5164; }}
  ul {{ margin: 2pt 0 4pt 0; padding-left: 14pt; }} li {{ margin-bottom: 1.5pt; }}
</style></head><body>

<!-- ===== PAGE 1 ===== -->
<div class="page">
  <div class="band">
    <h1>Retrieve Your Document</h1>
    <div class="sub">A controlled study of what changes the answers in a retrieval-augmented question answering system</div>
    <div class="who"><b>Khan Ahmed</b> and <b>Arunachalam Thyagarajan</b> &nbsp;|&nbsp; CS 5130, Northeastern University, Fall 2026<br>
    GitHub: <a href="https://github.com/khanbilal-devop/RETRIEVE-YOUR-DOCUMENT">github.com/khanbilal-devop/RETRIEVE-YOUR-DOCUMENT</a></div>
  </div>

  <h2><span class="n">1</span>Summary</h2>
  <div class="row"><div class="lab" style="background:var(--navy)">Problem</div>
    <div class="txt">People need short, correct answers from company documents, with the sources, and an honest &ldquo;could not find&rdquo; when the documents do not hold the answer. A retrieval-augmented generation (RAG) system [1] finds the best passages (chunks) and lets a language model answer from them. But many choices sit in between (how a PDF is read, how text is chunked, how chunks are indexed, which model answers), and it is unclear which ones matter. We built a <b>controlled experiment</b> to measure each one.</div></div>
  <div class="row"><div class="lab" style="background:var(--navy)">Dataset</div>
    <div class="txt">The RAG-Multi-Corpus benchmark [2]: <b>5 fictional companies</b>, their documents in Markdown, DOCX and PDF, and <b>1,071 questions</b>, each with the supporting facts a complete answer needs. The companies are fictional, so an answer without evidence is invented.</div></div>
  <div class="row"><div class="lab" style="background:var(--navy)">What we did</div>
    <div class="txt">We built a nine-layer pipeline and ran every combination of <b>4 document sources</b> (Markdown, DOCX, two PDF readers) &times; <b>3 chunk types</b> (plain, with heading path, enriched) &times; <b>7 answering models</b> = <b>84 answer sets, 89,964 answers</b>, each judged by Claude Sonnet.</div></div>

  <div class="tiles">
    <div class="tile" style="background:var(--navy)"><div class="big">+26</div><div class="small">points from adding the heading path to every chunk, for every model and format</div></div>
    <div class="tile" style="background:var(--navy)"><div class="big">42% &rarr; 74%</div><div class="small">questions whose top 5 chunks hold the full answer</div></div>
    <div class="tile" style="background:var(--navy)"><div class="big">+0.3</div><div class="small">points from LLM enrichment on top of the path</div></div>
    <div class="tile" style="background:var(--navy)"><div class="big">+8.2</div><div class="small">Qwen3-8B over Qwen2.5-7B: a newer generation beats a bigger model</div></div>
  </div>
  <div class="callout"><b>Bottom line.</b> The chunks matter most, the model second, the document format least. And when the chunks lack the answer, a smarter model does not save you: the newer models invent answers more often than the older ones.</div>

  <h3>How the pieces fit</h3>
  <figure><img src="../images/architecture.png" alt="architecture" style="max-height:140pt"><figcaption>Figure 1. The index is built once per document source (layers 1&ndash;6); each question is then retrieved, answered, judged and scored (layers 7&ndash;9).</figcaption></figure>
</div>

<!-- ===== PAGE 2 ===== -->
<div class="page">
  <h2><span class="n">2</span>Architecture and method</h2>
  <p>Nine layers, each its own folder reading the output of the one before. Every result is committed, and one command (<code>docker compose up --build</code>) reruns the whole pipeline.</p>
  <div class="grid">
    <div class="chip" ><b><span class="no">1</span>Ingestion</b>Registers each file by SHA-256 id; rejects bad files.</div>
    <div class="chip" ><b><span class="no">2</span>Parsing</b>Typed blocks under headings. Markdown [8], DOCX [9], PDF with PyMuPDF [10] and Docling [11].</div>
    <div class="chip" ><b><span class="no">3</span>Chunking</b>Written rules: one block is one chunk, lists and tables stay whole, tiny blocks merge. Each chunk keeps its heading <i>path</i>. 11,984 chunks.</div>
    <div class="chip" ><b><span class="no">4</span>Enrichment</b>Qwen2.5-32B adds a summary, questions and keywords to every chunk (GPU, vLLM [7]).</div>
    <div class="chip" ><b><span class="no">5</span>Embedding</b>BGE-M3 [3] vectors, 1,024 numbers per chunk.</div>
    <div class="chip" ><b><span class="no">6</span>Indexing</b>Chroma [12] for plain and path chunks; Qdrant [13] with a BM25 [5] index for enriched.</div>
    <div class="chip" ><b><span class="no">7</span>Retrieval</b>Top 5 inside the question&rsquo;s own company. Enriched: 3 searches, rank fusion [4], reranker [3].</div>
    <div class="chip" ><b><span class="no">8</span>Answering</b>7 models [6][14][15] read only the 5 chunks, cite them, or say &ldquo;could not find&rdquo;. Temperature 0.</div>
    <div class="chip" ><b><span class="no">9</span>Evaluation</b>Claude Sonnet [16] judges each answer; score = correct + 0.5 &times; partly, out of 100, with 95% intervals.</div>
  </div>
  <div class="types">
    <div style="background:#4A6486"><b>Plain</b><br>chunk text only</div>
    <div style="background:#2E4C75"><b>With path</b><br>heading path + text</div>
    <div style="background:#1F3A5F"><b>Enriched</b><br>path + text + summary, questions, keywords</div>
  </div>
  <p class="small">Quality: 1,187 automated tests (99% coverage), every library pinned to its exact version, benchmark and embedding models pinned to a commit. Enrichment and answering ran on a GPU cluster; all else runs on a laptop. We also judged, per question, whether the top 5 chunks held the <i>full</i>, <i>part</i> or <i>none</i> of the supporting facts, and split every answer by that verdict.</p>

  <h2><span class="n">3</span>Results</h2>
  <h3>3.1 Did the top 5 chunks hold the whole answer? (1,071 questions)</h3>
  <figure><img src="../images/retrieval_by_chunk_type.png" alt="retrieval by chunk type" style="max-height:150pt"><figcaption>Figure 2. Share of questions whose top 5 hold the full answer, by chunk type and document format.</figcaption></figure>
  <p>The heading path adds 30 to 34 points on every format and enrichment adds nothing on top. On a 100-question sample, our path chunks match the benchmark authors&rsquo; own (a useful chunk in the top 5 for 95 questions against 96). <span class="small">The path run used a cheaper judge setup, not calibrated against the other two.</span></p>
</div>

<!-- ===== PAGE 3 ===== -->
<div class="page">
  <h3>3.2 Answer score out of 100 (all 1,071 questions, average of four sources)</h3>
  <table>
    <tr><th class="l">Model</th><th>Overall</th><th>Plain</th><th>With path</th><th>Enriched</th></tr>
    {score_rows}
  </table>
  <ul>
    <li><b>Chunk type &gt; model &gt; format:</b> plain to path moves the score 26.0 points, the model 8.3, the format 3.6 (PDF with PyMuPDF is the only costly format, 73.6 against 75.6 to 77.1).</li>
    <li><b>The four Qwen3 models tie</b> (gaps 0.3 or less, intervals hold 0). The FP8 copy equals the full model, and the 8B and the mixture-of-experts model take a quarter of the time of the 32B.</li>
    <li><b>Generation beats size:</b> Qwen2.5-7B to Qwen3-8B +8.2 (95% interval +7.1 to +9.3); Qwen3-8B to Qwen3-32B +0.2, a tie.</li>
  </ul>

  <h3>3.3 Retrieval decides the answer; the model decides how it fails</h3>
  <figure><img src="../images/answers_by_retrieval.png" alt="answers by retrieval" style="max-height:130pt"><figcaption>Figure 3. What the 7 models answered (all 89,964 answers), split by what the top 5 chunks held.</figcaption></figure>
  <div class="cards">
    <div class="card" ><b class="t">Full answer retrieved</b><span class="num" >92&ndash;98% right</span>Newer generation wins: Qwen3 97.2&ndash;97.7%, Qwen2.5-32B 94.9%, Qwen2.5-7B 91.8%. Model quality matters only once the right chunks are there.</div>
    <div class="card" ><b class="t">Part of the answer retrieved</b><span class="num" >55&ndash;56% overreach</span>Newer models answer in full beyond the evidence (older: 44&ndash;46%) and refuse far less (7&ndash;8% against 19&ndash;23%).</div>
    <div class="card" ><b class="t">None of the answer retrieved</b><span class="num" >24% vs 53% invented</span>Qwen2.5-32B invents an answer 24% of the time, Qwen3-8B 53%. Older models stay more grounded; within a generation the bigger model is better.</div>
  </div>

  <div class="callout"><b>Practical advice.</b> Put the heading path in every chunk, skip enrichment unless a 24B&ndash;32B model is used, read PDFs with Docling, and use Qwen3-8B or Qwen3-30B-A3B as the default model.</div>
  <p class="small"><b>Limits.</b> The judge is an LLM and no person has checked its labels. 133 of 89,964 answers hit the 600-token cap. The benchmark&rsquo;s HTML and PPTX files are not parsed; the step-by-step reasoning layer and a live question-answering app from the proposal were not built.</p>

  <h2><span class="n">4</span>Statement of contributions</h2>
  <div class="todo"><b>To be completed by the authors:</b> full names of Khan Ahmed and Arunachalam Thyagarajan and how each member contributed.</div>
</div>

<!-- ===== PAGE 4 ===== -->
<div class="page">
  <h2><span class="n">5</span>References</h2>
  <div class="refs">
  <p>[1] P. Lewis et al., &ldquo;Retrieval-augmented generation for knowledge-intensive NLP tasks,&rdquo; <i>NeurIPS</i>, 2020.</p>
  <p>[2] U. Allu, &ldquo;RAG-Multi-Corpus,&rdquo; benchmark of five fictional companies and 1,252 questions. github.com/udayallu/RAG-Multi-Corpus</p>
  <p>[3] J. Chen et al., &ldquo;BGE M3-Embedding: multi-lingual, multi-functionality, multi-granularity text embeddings through self-knowledge distillation,&rdquo; arXiv:2402.03216, 2024 (BGE-M3 and BGE reranker v2-m3, BAAI).</p>
  <p>[4] G. V. Cormack, C. L. A. Clarke and S. Buettcher, &ldquo;Reciprocal rank fusion outperforms Condorcet and individual rank learning methods,&rdquo; <i>Proc. SIGIR</i>, 2009.</p>
  <p>[5] S. Robertson and H. Zaragoza, &ldquo;The probabilistic relevance framework: BM25 and beyond,&rdquo; <i>Found. Trends Inf. Retr.</i>, 3(4), 2009.</p>
  <p>[6] Qwen Team, &ldquo;Qwen2.5 technical report,&rdquo; arXiv:2412.15115, 2024.</p>
  <p>[7] W. Kwon et al., &ldquo;Efficient memory management for large language model serving with PagedAttention,&rdquo; <i>Proc. ACM SOSP</i>, 2023 (vLLM 0.11.2).</p>
  <p>[8] markdown-it-py 4.3.0, Executable Books. github.com/executablebooks/markdown-it-py</p>
  <p>[9] python-docx 1.2.0, S. Canny et al. github.com/python-openxml/python-docx</p>
  <p>[10] PyMuPDF 2.2, Artifex Software. github.com/pymupdf/PyMuPDF</p>
  <p>[11] C. Auer et al., &ldquo;Docling technical report,&rdquo; arXiv:2408.09869, 2024 (docling 2.156.0).</p>
  <p>[12] Chroma 1.5.9, open-source embedding database. github.com/chroma-core/chroma</p>
  <p>[13] Qdrant 1.20.0 (qdrant-client) and FastEmbed 0.9.1. github.com/qdrant/qdrant</p>
  <p>[14] A. Yang et al. (Qwen Team), &ldquo;Qwen3 technical report,&rdquo; arXiv:2505.09388, 2025.</p>
  <p>[15] Mistral AI, &ldquo;Mistral-Small-3.2-24B-Instruct-2506,&rdquo; model card. huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506</p>
  <p>[16] Anthropic, Claude Sonnet (answer judge, run as Claude Code agents; anthropic SDK 2.21.0). anthropic.com</p>
  <p>[17] N. Reimers and I. Gurevych, &ldquo;Sentence-BERT,&rdquo; <i>Proc. EMNLP</i>, 2019 (sentence-transformers 6.3.0); T. Wolf et al., &ldquo;Transformers: state-of-the-art natural language processing,&rdquo; <i>EMNLP Demos</i>, 2020 (transformers 5.24.1); A. Paszke et al., &ldquo;PyTorch,&rdquo; <i>NeurIPS</i>, 2019 (torch 2.15.0).</p>
  <p>[18] PyYAML 6.0.4; pytest 9.2.0; pytest-cov 7.1.0; tqdm 4.70.1; huggingface-hub 1.33.0.</p>
  </div>
</div>
</body></html>"""
open("report.html", "w").write(html)
