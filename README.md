# Pairrot

Logical learning of language with Tsetlin machines.

**Habteab Teame**

Pairrot asks a Tsetlin machine to decide whether two posts from the 20 Newsgroups collection belong to the same category. Each example is a pair of distinct posts. The label is 1 when the posts share a category and 0 when they do not. The model sees only which words are present. The category name is used to build the label, and it is not a feature.

The comparison is between a vanilla Tsetlin machine and a second Tsetlin machine trained on the first machine's clause outputs. Both use specificity `s = 1.0`. The official test pairs are built and left unread until the final comparison. Scores below are validation accuracy.

## How a pair becomes a prediction

```mermaid
flowchart LR
  posts["20 Newsgroups<br/>20 categories"] --> split["Train, validation, test<br/>by the official date split"]
  split --> pairs["Balanced pairs<br/>two distinct posts"]
  pairs --> label["Y = 1 same category<br/>Y = 0 different"]
  pairs --> words["One vocabulary<br/>word present or absent"]
  words --> row["One row<br/>Post A, then Post B"]
  row --> vanilla["Vanilla Tsetlin machine<br/>s = 1.0"]
  vanilla --> upper["Clause outputs<br/>plus shared words"]
  upper --> second["Second Tsetlin machine<br/>s = 1.0"]
  label --> vanilla
  label --> second
```

A feature is 1 when the word occurs in that post and 0 when it does not. Post A occupies the first half of the row and Post B the second half. The second machine reads two kinds of bits: whether each vanilla clause fired, and whether each vocabulary word is present in both posts.

```mermaid
flowchart TB
  subgraph pair ["One training example"]
    A["Post A"]
    B["Post B"]
  end
  A --> XA["Word bits for Post A"]
  B --> XB["Word bits for Post B"]
  XA --> clause["Vanilla clauses"]
  XB --> clause
  clause --> shared["Words present in both posts"]
  clause --> vote["Second-level clauses vote"]
  shared --> vote
  vote --> yhat["Predicted Y"]
```

At `s = 1.0` with boost left off, a true literal is not added to a clause. That is the reasoning-by-elimination setting. With boost on, a firing clause can include every literal that is true for the current pair. The two settings are reported separately.

## Validation accuracy

The saved dashboard models use full posts, 300 topical words chosen on the training posts, 30,000 training pairs, and boost on.

| Model | Epoch | Training | Validation |
| --- | ---: | ---: | ---: |
| Vanilla Tsetlin machine, 800 clauses, T = 50 | 63 | 0.792 | 0.740 |
| Second Tsetlin machine, 200 clauses, T = 50 | 8 | 0.718 | 0.712 |

The vanilla score is epoch 63. The exact validation is 0.740. The second machine was trained on the clauses from vanilla epoch 32, before this later training.

The required cleaned comparison removes headers, footers, and quotes, and uses the 1,000 most frequent words. On those pairs the scores stay near chance.

| Setting | Vanilla | Hierarchical tree |
| --- | ---: | ---: |
| Boost off | 0.517 | 0.501 |
| Boost on | 0.523 | 0.529 |

`hierarchical/hierarchical_tsetlin.py` holds a tree of clauses: leaves are grouped, and a clause can require a pattern in both posts. The number on the dashboard is the second Tsetlin machine. This computer has no NVIDIA GPU, so `PyHierarchicalTsetlinMachineCUDA` was not run. The dataset catalog, confusion matrices, and archived runs are in [`docs/datasets.md`](docs/datasets.md).

## Layout

| Folder | Role |
| --- | --- |
| [`dataset/`](dataset/) | Download the by-date collection, cut the validation posts, and write the pairs. |
| [`code/`](code/) | Train and save the vanilla Tsetlin machine. |
| [`hierarchical/`](hierarchical/) | Train the second level, and keep the clause tree. |
| [`backend/`](backend/) | Serve the dashboard and the saved scores. |
| [`frontend/`](frontend/) | The dashboard page. |
| [`docs/`](docs/) | Dataset catalog, experiment log, and report draft. |

## Run

From the repository root, with Python 3.13:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python dataset\prepare_data.py
```

`train.bat` trains the required cleaned run: headers, footers, and quotes removed, 1,000 frequent words, `s = 1.0`, boost off. The test pairs are not scored.

`run_best.bat` repeats the flexible experiment: full posts, a topical vocabulary, and boost on.

`start.bat` opens the dashboard at [http://127.0.0.1:8000](http://127.0.0.1:8000). The page reads the saved validation scores, the epoch chart, and a small pair preview.

## Documents

- [`docs/datasets.md`](docs/datasets.md) records every prepared folder and which scores are saved.
- [`docs/experiment_log.md`](docs/experiment_log.md) records what each run asked and what it returned.
- [`docs/report.md`](docs/report.md) is the written report.
