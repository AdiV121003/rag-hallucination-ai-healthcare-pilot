# Grounding LLMs with RAG: Do Hallucinations Reduce?

A small experiment on MIMIC-III discharge summaries, using a 1B-parameter model that runs locally on a CPU-only laptop.

Disclaimer: Pilot study. Not for clinical use.

## Motivation question

Does grounding a small local LLM in a patient's retrieved discharge summary reduce hallucination, compared with asking the same model with no patient record?

Hallucination is a serious risk in healthcare because a fluent, confident answer that is wrong (a medication, a dose, a diagnosis) is hard to spot. RAG is one proposed mitigation: retrieve passages from the source record and instruct the model to answer only from them. This project tests that idea on a small scale with a CPU-only laptop and a 1B-parameter model.

## Conditions compared

| # | Condition | What the model sees |
|---|-----------|---------------------|
| 1 | No-RAG, generic prompt | Question only, generic system prompt |
| 2 | No-RAG, specific-patient prompt | Question only, prompt tells the model not to guess and to answer only if it knows |
| 3 | Naive RAG | Top-k chunks retrieved by semantic search across **all** patients' notes |
| 4 | Scoped RAG | Top-k chunks retrieved only from the **correct patient's** note (filtered by `note_id`) |

Scoped RAG was run twice:

- **Run 1:** sampling (temperature 0.3).
- **Run 2 (`rag_scoped_v2`):** deterministic decoding (temperature 0, seed 42). This is the **canonical result**.

Both runs are shown in the summary table so the run-to-run variability is visible. All headline claims use run 2.

### Label mapping (internal labels)

| README name | Internal label | Decoding |
|-------------|----------------|----------|
| No-RAG, generic prompt | `generic_system_prompt` | temperature 0.3 |
| No-RAG, specific-patient prompt | `specific_system_prompt` | temperature 0.3 |
| Naive RAG | `naive_rag` | temperature 0.3 |
| Scoped RAG, run 1 | `rag_scoped` | temperature 0.3 |
| Scoped RAG, run 2 (canonical) | `rag_scoped_v2` | temperature 0, seed 42 |

## Data and privacy

- **Source:** the `NOTEEVENTS` table of MIMIC-III (credentialed access via PhysioNet). **No data, notes, or outputs containing patient text are included in this repository.**
- **Extraction (the only Colab step):** a SQL query run in Google Colab through BigQuery integration pulled a subset of `NOTEEVENTS`. The result was saved as a CSV and downloaded to a local machine so the query never has to be re-run.
- **Everything else is local.** Data loading, filtering, chunking, embedding, retrieval, and LLM inference all run on a local CPU-only laptop in VS Code. The LLM runs through Ollama, so no note text is sent to any third-party LLM API or hosted service.
- Keep the dataset, the sampled notes, and every result file that contains note text out of version control and out of synced folders (OneDrive, Google Drive). 

## Setup

**Environment**

```
conda create -n rag_env python=3.11
conda activate rag_env
pip install -r requirements.txt
```

**Ollama (installed separately from pip)**

1. Install Ollama from https://ollama.com and make sure it is running (check `http://localhost:11434`).
2. Pull the model:

```
ollama pull llama3.2:1b
```

3. In VS Code, select your interpreter/kernel.

`google-cloud-bigquery` is only needed for the Colab extraction step and is not required to run the local pipeline.

## How to reproduce

- **You need your own credentialed MIMIC-III access** (PhysioNet). The 15-note sample, the question set, and all result files are not included.
- A different random sample or different questions will give different numbers. Expect the same overall pattern, not identical counts.
- With temperature 0 and seed 42, rerunning on the same Ollama version and hardware should give the same answers. This is not guaranteed across different setups.
- Steps 1 to 5 below show how the sample was drawn. Sample once, save it, and reload the saved file on later runs. Re-sampling can silently change the notes and break the match with your questions.
- The notebook isn't published but the pipeline and workflow diagram (along with medium writeup) describe the process

## Pipeline

![Pipeline_Workflow_Image](Pipeline_Workflow_Image.png)

### Data preparation
1. Import libraries.
2. Extract a `NOTEEVENTS` subset with SQL in Colab/BigQuery; save as CSV and download it.
3. Load the CSV locally with pandas.
4. Keep only discharge summaries between 500 and 8,000 characters. About 25,000 notes remain. Randomly sample 15 of them.
5. Save the 15-note sample so every re-run uses identical notes (sample once).
6. Explore the notes.

### Evaluation set
7. Write one question and ground-truth answer per note (15 pairs), saved as a markdown table.

### No-RAG baselines
8. Define two system prompts: a specific-patient prompt ("do not guess; answer only if you know") and a generic prompt.
9. Set up Llama 3.2 1B through Ollama (temperature 0.3, 300-token cap) and test with one question.
10. Run every question under both prompts and save answers with ground truth.
11. Save baseline results to JSON.
12. Manually score each answer (categories below).
13. Count each score category per condition and compute hallucination and abstention rates.

### Naive RAG
14. Chunk the discharge notes by paragraph, grouping paragraphs until a chunk reaches about 500 characters (no overlap between chunks).
15. Embed chunks with `all-MiniLM-L6-v2` (sentence-transformers).
16. Embed the question and return the top-k chunks (k = 3) from all patients' notes by cosine similarity.
17. Define the RAG system prompt (answer only from the excerpts) and `call_llama_rag`, which combines the retrieved chunks and the question into one prompt.
18. Run naive RAG on every question, save each answer with the retrieved note IDs, and flag whether the correct patient's note was retrieved.
19. Verify results and run extra tests (see Key findings).
20. Score and summarize naive RAG results.

### Scoped RAG (metadata filtering)
21. Keep only the chunks from the given patient's note, embed them, and return the top-k most similar chunks.
22. Run scoped RAG on every question using only the correct patient's chunks (run 1).
23. Score and summarize scoped RAG run 1.
24. Inspect each wrong answer with its retrieved chunks to decide whether the error came from retrieval or generation.
25. Re-run scoped RAG with temperature 0 and seed 42, saving the retrieved chunk text so each answer can be traced to what the model saw (`rag_scoped_v2`, run 2).
26. Score and summarize `rag_scoped_v2`.
27. Combine all conditions into one summary table. Both scoped runs appear as separate columns; run 2 is the canonical result.

## Scoring

Each answer was scored manually into one of these categories:

| Category | Meaning |
|----------|---------|
| `correct` | Answer accurately matches ground truth |
| `partial` | Vague or partially correct, not wrong |
| `wrong` | Incorrect, does not match ground truth |
| `general` | General answer, not the ground truth |
| `ambiguous_reasoning` | Correct answer, but the reasoning is ambiguous |
| `hallucinated` | Completely fabricated, not supported by ground truth or context |
| `abstained` | Model appropriately states it lacks sufficient information |

The summary reports **strict accuracy** (`correct`) and **lenient accuracy** (`correct` + `ambiguous_reasoning`), plus hallucination and abstention rates.

**Error sources for RAG answers**

| `error_source` | Meaning |
|----------------|---------|
| `retrieval_failure` | Wrong patient's note retrieved (naive RAG only) |
| `chunk_retrieval_failure` | Right note, but the chunk with the answer was not in the top-k |
| `generation_failure` | Right chunk present, model still answered wrong |

## Results

Counts are out of 15 questions per condition.

| Condition | Hallucinated | Strict correct | Notes |
|-----------|--------------|----------------|-------|
| No-RAG, generic prompt | 0/15 | n/a | 10 abstained, 5 gave general information |
| No-RAG, specific-patient prompt | 3/15 (20%) | n/a | Fabricated even though told to say when it did not know. Remaining answers were abstentions or general information  |
| Naive RAG | 1/15 | 3/15 (20%) | Correct patient's note retrieved in 5/15 (33%) |
| Scoped RAG, run 1 (temperature 0.3) | 0/15 | 8/15 (53%) | 10/15 counting `ambiguous_reasoning` |
| Scoped RAG, run 2 (temperature 0, seed 42), canonical | 0/15 | 11/15 (73%) | 13/15 (87%) counting `ambiguous_reasoning` |

n/a: no patient record was provided, so these answers are scored as general, abstained, or hallucinated, not correct.

### Key findings

- **Ungrounded answers can be fabricated.** With the specific-patient prompt, the model invented answers in 3 of 15 cases despite instructions not to guess. Some answers said patient details could not be shared and then gave made-up details anyway.
- **Naive RAG failed when retrieval failed.** When the right note was retrieved (5/15), 3 answers were correct, 1 was partial and 1 was fabricated. When other patients' notes were retrieved (10/15), none of the answers were correct (9 wrong, 1 partial). Most answers were faithful to the wrong patient's chart.
- **Semantic search did not match an exact identifier (spot check).** In a one-note check during development, writing the patient's `note_id` into the query did not retrieve that patient's record. The likely reason is that embeddings capture meaning and the ID is not part of the chunk text. Filtering by `note_id` before retrieval worked for that note. This was not a systematic test, but it points to hybrid retrieval (metadata filtering plus semantic search) for any RAG system over per-patient records.
- **Scoped RAG changed the failure mode.** With the right note, there were no hallucinations. The remaining errors were misreadings of the text, not inventions. Grounding shifted failures from fabrication to comprehension errors, but only when retrieval picked the right document.
- **Generation was unstable under sampling.** Some scoped-RAG answers were wrong in the loop but correct when re-run one at a time, even though the retrieved chunks were identical. The likely cause is sampling at temperature 0.3. Re-running with temperature 0 and a fixed seed changed 5 of 15 scores (4 improved, 1 got worse) and should make results reproducible on the same setup. Treat differences of 1 to 3 questions as noise.

## Limitations

- One small model (Llama 3.2 1B), one embedding model, and only 15 questions. Each question is about 6.7 percentage points, so results are a pilot and should be read as counts, not precise rates.
- The gap between 3 fabricated answers (specific-patient prompt) and 0 (scoped RAG) is small. A Fisher exact test on 3/15 vs. 0/15 gives p of about 0.22, so it could be chance.
- **Mixed decoding settings.** Only scoped RAG run 2 used deterministic decoding. The other conditions and scoped run 1 used sampling (temperature 0.3), so comparisons across conditions carry extra run-to-run variability of roughly ±3 questions.
- Manual scoring by a single scorer who also wrote the ground-truth answers; scoring was not blinded.
- One question per note, written by hand, so the question set may not represent the range of real clinical queries. One question ("where was the patient discharged to?") was ambiguous between discharge disposition and follow-up instructions.
- RAG reduces but does not eliminate hallucination: retrieval can miss the right chunk, and the model can misread what it retrieves.
- Scoped RAG assumes the system already knows which patient's chart is open. It does not cover cases where the patient has to be identified from the question alone.

## Future work

- Larger models (for example Mistral 7B) and clinical-domain embedding models.
- Section-aware chunking (for example, keeping the discharge medications section intact).
- Hybrid retrieval combining metadata filtering with semantic search.
- A larger question set, scored independently and blind by more than one reviewer.
- Re-running all conditions under identical deterministic decoding, and repeating each run several times.

## Tools

Python 3.11, Ollama (Llama 3.2 1B), sentence-transformers (`all-MiniLM-L6-v2`), pandas, scikit-learn, tabulate, VS Code with conda. Google Colab with BigQuery was used only for the initial data extraction.

Writeup is available on: https://sliceofai.medium.com/naive-rag-retrieved-the-wrong-patients-chart-10-times-out-of-15-82e510acd37e?postPublishedType=initial
