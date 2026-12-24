# Customer Master-Data Deduplication (Entity Resolution)

**Client (fictional):** Kestrel & Finch Home Goods, a multi-branch home-goods retailer. All names, addresses, emails and phone numbers in this project are synthetic.

## Client problem

The retailer keeps customers in three systems that were never reconciled:

| Source | What it holds | Typical defects |
|---|---|---|
| CRM | full profile | nicknames, typos, missing email |
| ECOM (web shop) | email-first accounts | upper-case/typo emails, moved addresses |
| POS loyalty | phone-first sign-ups at the till | email and birth date mostly missing |

The same person shows up as "Bill Novak / (555) 111-2222" in POS, "William Novak / w.novak@…" in the web shop and "Will Nowak / 555.111.2222" in CRM. Marketing double-mails people, loyalty points are split, and customer counts are inflated. Family members share an address and phone number, so a naive "same phone = same person" rule merges people who must stay apart.

## Solution

A small, dependency-light Python package (`erdedup`) that:

1. **Generates realistic test data** with known answers: a seeded generator writes CRM/ECOM/POS exports plus a separate truth table (record → real customer). Noise: typos, nicknames, swapped first/last names, 6 phone formats, address abbreviations, missing fields, date day/month swaps, moves and surname changes (hard positives), and households that share address + phone (hard negatives).
2. **Normalizes** names (accents, case, nickname → formal name), phones (last 10 digits), emails, addresses (`St.` → `street`, `Apt`/`#` → `apartment`), postcodes and dates.
3. **Blocks** to avoid comparing every pair: 5 key-based passes (phone, email, Soundex surname + postcode, order-free Soundex name pair for swapped names, birth date + initial) plus two sorted-neighbourhood passes (window 5). Oversized blocks are skipped.
4. **Compares** each candidate pair with 15 features: Jaro-Winkler (own implementation), swapped-name similarity, token-set ratio, nickname flag, exact email/phone/postcode/DOB with explicit "missing" indicators, address token-set.
5. **Matches** with logistic regression trained on a separately generated, labelled sample (the "clerk-labelled" set), and compares against an **unsupervised Fellegi-Sunter model fitted by EM** (no labels needed).
6. **Tunes thresholds** on grouped out-of-fold scores of the training set only: `t_best` (best F1), `t_high` (precision ≥ 99%, auto-merge) and `t_low` (recall ≥ 99.5%, lower edge of the manual-review band).
7. **Clusters** auto-merge edges transitively with union-find.
8. **Builds golden records** with written survivorship rules, and writes a **manual-review queue** (side-by-side pairs with a suggested action and an empty `reviewer_decision` column).
9. **Reports** pairwise precision/recall/F1, cluster metrics (B-cubed, ARI, exact-cluster rate), blocking reduction ratio and pair completeness, an Excel summary and charts.

## Architecture

```
 CRM.csv  ECOM.csv  POS.csv           (data/production_records.csv, one file with a `source` column)
     \       |       /
      v      v      v
  +-------------------+     +------------------------+
  | normalize.py      | --> | blocking.py            |  7 passes -> union of candidate pairs
  +-------------------+     +------------------------+
                                       |
                                       v
                            +------------------------+
                            | features.py            |  15 comparison features per pair
                            +------------------------+
                                       |
           labelled sample             v
  data/train_* --> train() --> +------------------------+     FellegiSunter (EM) baseline
                               | matcher.py (LogReg)     | --> p(match)
                               +------------------------+
                                  |                |
                        p >= t_high|                |t_low <= p < t_high
                                  v                v
                     +-------------------+   +----------------------+
                     | clustering.py     |   | review_queue.csv      |
                     | union-find        |   | (human decision)      |
                     +-------------------+   +----------------------+
                                  |
                                  v
                     +-------------------+     +---------------------------------+
                     | golden.py         | --> | golden_records.csv              |
                     | survivorship      |     | dedup_summary.xlsx, charts, json|
                     +-------------------+     +---------------------------------+
```

Survivorship rules (`erdedup/golden.py`):

| Field | Rule |
|---|---|
| first name | most frequent nickname-canonical name; tie → CRM > ECOM > POS, then newest |
| last name | most frequent normalized surname; same tie-break |
| email | newest non-empty email from ECOM, else CRM, else POS |
| phone | most frequent normalized phone; tie → newest |
| address, city, postcode | taken together from the newest record that has an address (handles moves) |
| date of birth | most frequent non-empty value |

Each golden record also lists `source_record_ids`, `sources`, `n_records` and `field_conflicts` (how many fields disagreed inside the cluster) for lineage and audit.

## How to run

```bash
python3 -m pip install -r requirements.txt
python -m erdedup.demo              # uses the bundled CSVs in data/, about 25 s
python -m erdedup.demo --regenerate # rebuild data/ from the seeded generator first
python -m erdedup.demo --small      # tiny fresh dataset, a few seconds
```

Outputs in `outputs/`:

- `golden_records.csv`: one row per resolved customer
- `review_queue.csv`: uncertain pairs for a data steward
- `dedup_summary.xlsx`: metrics, blocking passes, LR coefficients, Fellegi-Sunter m/u table, cluster sizes, samples
- `metrics.json`: every number quoted below
- `score_distribution.png`, `precision_recall.png`, `blocking_passes.png`

## How to test

```bash
python -m pytest -q
```

73 tests: similarity functions against reference values (Jaro-Winkler "martha/marhta" = 0.9611, Soundex reference codes), normalization edge cases, generator determinism and noise, blocking keys and stats, thresholds, Fellegi-Sunter EM on toy data, union-find, survivorship rules, metrics, and a full end-to-end demo run into a temp folder.

## Measured results (from `python -m erdedup.demo`, numbers copied from `outputs/metrics.json`)

Training set: 800 customers → 1,660 records, 14,610 candidate pairs, 1,279 true matches (out-of-fold F1 at `t_best` = 0.9809).
Production set (different seed, never used for training or threshold tuning): 2,000 customers → **3,970 records** (CRM 1,303, ECOM 1,346, POS 1,321).

**Blocking**

| Metric | Value |
|---|---|
| All possible pairs | 7,878,465 |
| Candidate pairs after blocking | 42,468 |
| Reduction ratio | **0.9946** |
| Pair completeness (true matches kept) | **0.9908** |
| Pair quality | 0.0684 |

**Pairwise matching (production set)**

| Setting | Precision | Recall | F1 |
|---|---|---|---|
| Logistic regression, pair decisions at `t_best` = 0.295 | 0.9656 | 0.9755 | 0.9705 |
| Logistic regression, pair decisions at `t_high` = 0.739 | 0.9871 | 0.9427 | 0.9644 |
| Fellegi-Sunter (EM, no labels), p ≥ 0.5 | 0.6449 | 0.9584 | 0.7710 |
| Clusters, transitive closure at `t_best` | 0.9024 | 0.9894 | 0.9439 |
| **Clusters, auto-merge at `t_high`** | **0.9753** | **0.9697** | **0.9725** |
| Clusters, auto-merge + review queue resolved correctly (ceiling) | 0.9759 | 0.9945 | 0.9851 |

Average precision: logistic regression 0.995, Fellegi-Sunter 0.930 (see `precision_recall.png`).

**Cluster level (auto-merge at `t_high`)**

| Metric | Value |
|---|---|
| Golden records produced / true customers | 2,043 / 2,000 |
| Exact cluster match rate | 0.953 |
| B-cubed precision / recall / F1 | 0.9922 / 0.9827 / 0.9874 |
| Adjusted Rand index | 0.9725 |
| Pairs sent to manual review | 788 (129 of them are true matches) |

Two findings worth telling a client:

- **Transitive closure amplifies errors.** At the F1-optimal pair threshold the pair decisions have precision 0.966, but after union-find the cluster precision drops to 0.902 because one wrong link chains two families together. Merging automatically only above the stricter `t_high` and routing the grey zone to people gives better clusters (F1 0.9725 vs 0.9439).
- **Supervision pays off.** A few hundred labelled customers lift pairwise F1 from 0.771 (unsupervised Fellegi-Sunter) to 0.9705.

Remaining errors are mostly household members who share surname, phone and address and happened to get the same first name (think "Sr./Jr."). Only email or birth date separates them, and both are often missing in POS data.

## What is tested / what is not

Tested (automatically, offline):

- every similarity, normalization, blocking, matching, clustering, survivorship and metric function, including edge cases (empty fields, NaN, unreachable thresholds, oversized blocks, single-class training data)
- determinism of the generator and that bundled CSVs equal the generator output
- the whole pipeline end to end on a small dataset, including every output file and Excel sheet

Not tested / limits:

- all data is synthetic; real CRM exports will have other noise (company accounts, transliterations, multiple emails per person), so features and thresholds must be re-tuned on a labelled sample of the client's data
- the review queue is produced but the loop that reads `reviewer_decision` back in is not implemented; the "after review" row is a ceiling that assumes reviewers decide every queued pair correctly
- the 99% precision target is met on training out-of-fold scores (thresholds are tuned there) but reaches 0.9871 pairwise on the production set
- runtime was measured only at about 4,000 records (about 25 s, pure Python comparisons); millions of records would need vectorised or parallel comparison and a different blocking budget
- no database, API or UI; input and output are CSV/Excel
