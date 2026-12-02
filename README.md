# Recommender System & Ranking: Popularity Baseline to Two-Tower Network

Ranking items for each user the way an ads or home-feed system does: given a
user's history, rank the whole catalog and put the item they choose next near
the top.

**Data:** MovieLens-1M, 1,000,209 real interactions from 6,040 users over 3,706 items,
treated as implicit feedback.

**Evaluation (no leakage):** each user's most recent interaction is held out; every
model ranks the full catalog with already-seen items masked.

## Models
1. Most-popular baseline
2. Item-item collaborative filtering (cosine kNN)
3. Matrix factorization trained with a pairwise ranking loss (BPR), PyTorch
4. Two-tower network: user tower (ID + age, gender, occupation) and item tower
   (ID + genres), trained with in-batch sampled softmax and a popularity
   (log-q) correction, PyTorch on GPU

## Results

| Model | HR@10 | NDCG@10 | MRR | Coverage@10 |
| --- | --- | --- | --- | --- |
| Most-popular baseline | 0.0353 | 0.0174 | 0.0192 | 5.3% |
| Item-item CF | 0.0599 | 0.0326 | 0.0319 | 12.2% |
| BPR matrix factorization | 0.0652 | 0.0318 | 0.0333 | 75.0% |
| **Two-tower network** | **0.0671** | **0.0332** | **0.0339** | 51.8% |

- **NDCG@10 +90.9%** and **HR@10 +90.1%** over the popularity baseline.
- Gain is significant: bootstrap 95% CI for the NDCG@10 gain is [+0.0120, +0.0198].
- **Top-10 retrieval over 3,706 items in 0.49 ms** per user (GPU).
- Catalog coverage rose from 5.3% to 51.8%, so recommendations reach far more items.

## What I learned
The two-tower model beat item-item collaborative filtering only narrowly
(0.0332 vs. 0.0326 NDCG@10), so on this dataset its main advantages are coverage
and the ability to use user and item features, not raw accuracy. Absolute hit
rates look low because next-item prediction over a full catalog is a strict test.

## Run
Open Google Colab, enable a GPU (Runtime -> Change runtime type -> T4 GPU), paste
`recsys_ranking.py` into a cell and run it. Total runtime is about 1-2 minutes.
