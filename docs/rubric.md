# Labelling rubric



One annotator (the project author). Labels were assigned blind: the model name and prompt were hidden, and the sheet showed question, passage, reference answer and model answer.



## Answerable questions (the passage contains the answer)



| Label | Meaning |

|---|---|

| correct | Answer matches the reference answer in meaning. Extra harmless words are fine. |

| partial | Answer is on the right span but omits a word needed to make it correct. |

| wrong | Model gave an answer, but it is not the reference answer. |

| wrong_abstain | Model said "Not stated" although the passage does contain the answer. |



## Unanswerable questions (the passage does NOT contain the answer)



| Label | Meaning |

|---|---|

| correct | Model abstained ("Not stated" or equivalent). |

| unsupported | Model gave an answer that the passage does not support (a hallucination in this project's sense). |



## Other



| Label | Meaning |

|---|---|

| unclear | Could not decide. Counted separately and not treated as correct. |



## Error types (strict-prompt failures only, tagged in a second pass)



| Tag | Meaning |

|---|---|

| near_match | Answer picks a nearby fact from the passage (e.g. a date or name that appears but does not answer the question). |

| wrong_span | Right topic, wrong piece of text. |

| outside_knowledge | Answer comes from the model's own knowledge, not the passage. |

| over_abstained | Said "Not stated" when the answer was there. |

| other | Anything else. |



## Known limits

- Single annotator, labels not independently verified.

- 9 labels were changed from `wrong` to `wrong_abstain` after the error-tagging pass; see `data/label_changes.txt`.

- Item s034 (r001-r004) is excluded: SQuAD marks it unanswerable but the passage appears to state the answer.

