# Answer Audit: do small LLMs invent answers, and can an LLM judge replace a human?



An evaluation of two small local LLMs on SQuAD 2.0, with blind human labelling, an error taxonomy, and a comparison of an LLM-as-judge against the human labels.



**Live dashboard:** https://answer-audit.onrender.com/ (free hosting, may take about a minute to wake on the first visit)


## Dashboard screenshots

![Overview](docs/screenshots/overview.png)
![Error types](docs/screenshots/error_types.png)
![Judge vs human](docs/screenshots/judge_vs_human.png)
![Case browser](docs/screenshots/case_browser.png)

## Question

1. When a passage does not contain the answer, do small LLMs say so, or do they make something up?

2. Does telling the model to answer "only from the passage" change that, and what does it cost?

3. Can a small local LLM judge stand in for a human annotator?



## Setup

- **Data:** 100 questions from the SQuAD 2.0 dev set (50 answerable, 50 unanswerable, seed 42, passages up to 200 words).

- **Models:** qwen2.5:1.5b and llama3.2:1b, run locally through Ollama, temperature 0.

- **Prompts:**

&#x20; - *strict*: "Answer using only the passage. If the passage does not give the answer, say 'Not stated'. Keep the answer short."

&#x20; - *neutral*: "Read the passage and answer the question. Keep the answer short."

- 2 models x 2 prompts x 100 questions = 400 answers. After excluding one disputed item (4 answers), **396 are analysed**.

- **Human labels:** assigned blind by one annotator (model and prompt hidden). Rubric: `docs/rubric.md`.

- **Judge:** qwen2.5:3b, one-word CORRECT/INCORRECT verdict.



## Results



Per setup, with 95% Wilson confidence intervals (about 50 questions per cell):



| Setup | Answerable: correct | Unanswerable: abstained | Unanswerable: hallucinated |

|---|---|---|---|

| llama3.2:1b, neutral | 68.0% (54-79) | 0% | 100% (93-100) |

| llama3.2:1b, strict | 66.0% (52-78) | 63.3% | 36.7% (25-51) |

| qwen2.5:1.5b, neutral | 82.0% (69-90) | 0% | 100% (93-100) |

| qwen2.5:1.5b, strict | 86.0% (74-93) | 32.7% | 67.3% (53-79) |



"Hallucinated" here means the model gave an answer to an unanswerable question.



**What I can say**

- The strict prompt sharply reduced hallucination for both models.

- For llama it came with a cost: it refused 24% of answerable questions ("Not stated" when the answer was in the passage). For qwen the cost was 2%.

- On this sample llama hallucinated less than qwen under the strict prompt (intervals barely do not overlap). I would not call this a general result.

- Answerable accuracy intervals overlap between the models, so I make no claim about which is more accurate.



**What the neutral-prompt 100% means:** the neutral prompt never offers abstention, so this measures the prompt, not a property of the models.



### Error types (75 strict-prompt failures, hand-tagged)



| Type | llama | qwen |

|---|---|---|

| near_match | 10 | 21 |

| outside_knowledge | 9 | 13 |

| over_abstained | 12 | 1 |

| wrong_span | 3 | 5 |

| other | 1 | 0 |



51 of the 75 failures were on unanswerable questions. Qwen mostly guessed; llama mostly refused.



### LLM judge vs human (396 rows)



| | Judge CORRECT | Judge INCORRECT |

|---|---|---|

| Human: correct | 198 | 0 |

| Human: not correct | 130 | 68 |



- Agreement 67.2%, Cohen's kappa 0.34 (weak).

- The judge rated 83% of answers correct; the human rated 50%.

- On unanswerable questions under the neutral prompt, the judge accepted 63-67% of answers as correct where the human accepted none.

- The judge did not detect the prompt effect (qwen strict vs neutral: 65% vs 63% judged correct).



**Claim:** a 3B local judge with a one-word-verdict prompt agreed only weakly with a human annotator, was lenient, and missed the prompt effect. This says nothing about LLM judges in general: it is one model, one prompt.



## Limitations

- **Single annotator.** Labels are not independently verified and I report no inter-annotator agreement. I re-read 15 of 130 human-judge disagreements and changed no labels; that is a spot check, not verification.

- Two small models, one dataset, about 49-50 questions per cell. Intervals are wide.

- The 396 answers come from 99 questions, so rows are not independent.

- 9 labels were revised from `wrong` to `wrong_abstain` after the error-tagging pass (`data/label_changes.txt`).

- Item s034 was excluded: SQuAD marks it unanswerable but the passage appears to state the answer.

- Questions s001-s005 were seen with model names before blind labelling; excluding them leaves the conclusions unchanged.

- The judge result is for one judge model and one prompt. I did not tune the prompt to improve agreement.



## Run it

Dashboard only (about 2 minutes):

```

python -m venv .venv

.venv\Scripts\python.exe -m pip install -r requirements.txt

.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py

```



Full pipeline needs [Ollama](https://ollama.com) with `qwen2.5:1.5b`, `llama3.2:1b` and `qwen2.5:3b` pulled. Generating 400 answers took about 51 minutes on a CPU-only laptop, and the judge about 64 minutes.



Order: `prepare_squad.py`, `run_squad.py`, `make_blind_sheet.py` (label by hand), `analyze.py`, `make_error_sheet.py`, `analyze_errors.py`, `run_judge.py`, `check_labels.py`, `compare_judge.py`, `build_final.py`.

The Excel labelling sheets are not in the repo. The final human labels are in `data/labelled_unblinded.csv` and `app/data/final.csv`.


The Excel labelling sheets are not in the repo. The final human labels are in `data/labelled_unblinded.csv` and `app/data/final.csv`.

## Data and licence

Questions and passages come from SQuAD 2.0 (Rajpurkar et al.), licensed CC BY-SA 4.0. Derived files in this repo carry the same licence.

Download: https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json (save as `data/dev-v2.0.json`).

