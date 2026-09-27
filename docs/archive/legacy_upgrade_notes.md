# Phase 4: RUMI feedback and fixed-pool upgrade

Date: 2026-09-17

## Implemented mechanism

- BM25 now uses one append-only index and one candidate list per question. M0,
  M1, M2, and M3 receive the same candidate IDs and scores; each record stores
  a candidate-pool hash for an audit.
- M3 (`RumiUtility`) uses hierarchical partial pooling, outcome-conditioned
  fractional responsibility updates, an explicit asymmetric feedback-noise
  channel, confidence-gated reranking, and a cold-start bonus.
- All utility models support weighted updates and count decay toward their
  priors. A selected set therefore contributes one effective observation in
  total when weights sum to one, rather than one duplicate observation per
  selected memory.
- LongMemEval feedback can be delayed by a configurable number of questions,
  and symmetric or asymmetric false-positive/false-negative noise is recorded
  explicitly. Pending feedback is flushed after the final question.
- The dataset adapter streams the top-level JSON array, so CPU runs with a
  small question limit do not materialize the 265 MB file and its nested list
  simultaneously. Retrieval-only BM25 additionally releases text/embedding
  payloads after indexing, keeping the 2 GiB container usable.

## CPU verification

- Unit tests: **36 passed, 1 skipped** (the skipped test is the existing
  optional-transformers dense check).
- Fixed-pool smoke run:
  `/root/autodl-tmp/RUMI/runs/phase4-fixed-bm25-m0m3-smoke-20260917`
  (5 questions, 20 records). All four methods had one identical candidate-pool
  hash per question and the mapping was M0=similarity, M1=independent,
  M2=hierarchical, M3=rumi.
- Real-data CPU fixed-pool run:
  `/root/autodl-tmp/RUMI/runs/phase4-fixed-bm25-m0m3-100-v2-20260917`
  (100 questions, 400 records, 81 seconds). All 100 questions had zero
  candidate-pool inconsistencies; every record carried `fixed_candidate_pool=1`
  and the four methods were M0/M1/M2/M3. Retrieval-only feedback is correctly
  absent, so identical evidence recall is expected at this stage.
- CPU mechanism gate:
  `/root/autodl-tmp/RUMI/runs/phase4-rumi-cpu-gate-final-v6-20260917`
  (3 feedback conditions × 16 seeds × 4 methods = 192 method units). Fast
  sensitivity runs are retained in the same `phase4-rumi-cpu-gate-*` family.

The gate is a synthetic mechanism check, not LongMemEval evidence. It shows
that the new M3 path is safe to execute, improves posterior MAE over the old
hierarchical broadcast M2 in the clean condition, and improves selection over
M0 in the tested settings. Its task-success advantage over M2 is not stable
under asymmetric/noisy delay (the final paired intervals cross or favor M2),
so this is an engineering gate, not a claim of universal RUMI improvement.
The dense BERT runner also cannot fit the current 2 GiB no-card container;
the full dense confirmation therefore requires the standard GPU state.

## Reproducibility and monitoring

Every runner writes `progress.json`, flushes one record at a time, and prints
the exact `watch -n 10 'cat .../progress.json'` command. Existing Phase 1--3
runs are left untouched; new runs use new directories.

## CPU optimization v7

The previous gate showed that M3's fractional attribution was too sparse under
delayed and noisy set-level feedback. The v7 candidate therefore adds three
calibrated controls:

- a 50% uniform responsibility floor, so a noisy label is not assigned almost
  entirely to one co-selected memory;
- effective negative-feedback mass 2.0 and positive-feedback mass 1.5, preserving
  unequal credit while allowing a failure of an OR-style set outcome to inform
  more than one item without broadcasting identical updates;
- a separate M3 ranking weight of 0.40 and no extra cold-start ranking bonus.

The full CPU gate is
/root/autodl-tmp/RUMI/runs/phase4-rumi-cpu-gate-final-v7-20260917
(3 conditions x 16 seeds x 4 methods = 192 units). Relative to M2, paired
bootstrap intervals were:

| condition | expected-success difference | estimate-MAE difference |
|---|---:|---:|
| clean immediate | +0.00082 [-0.00028, +0.00191] | -0.05924 [-0.06197, -0.05635] |
| asymmetric delayed | +0.00065 [-0.00048, +0.00165] | +0.00097 [-0.00272, +0.00491] |
| noisy long delay | -0.00018 [-0.00145, +0.00107] | -0.01162 [-0.01729, -0.00543] |

All success intervals include zero and do not show a reliable M3 loss; utility
estimation improves strongly in clean and long-delay conditions and is
non-inferior in the middle condition. This passes the CPU entry gate for the
next retriever/reader checks, but remains synthetic evidence rather than a
LongMemEval QA result.

The latest test suite has **38 passed, 1 skipped**. The optimized configuration
is configs/rumi-cpu-gate-final-v7.yaml.

A post-commit reproducibility rerun using the exact committed tree is stored at
/root/autodl-tmp/RUMI/runs/phase4-rumi-cpu-gate-final-v7-rerun-20260917. Its
paired values are identical to the v7 gate above; this rerun is the authoritative
artifact for the committed implementation.
