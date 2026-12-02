"""
Recommender System & Ranking: from popularity baseline to a two-tower model
===========================================================================

Data: MovieLens-1M (1,000,209 real ratings, 6,040 users, ~3,700 items),
treated as implicit feedback ("the user interacted with this item").

Same problem as ranking restaurants/stores for a user on a home feed:
given a user's history, rank the whole catalog and put the next item
they actually choose near the top.

Models (each one must beat the one before it to justify its complexity):
  1. Most-popular baseline
  2. Item-item collaborative filtering (cosine kNN)
  3. Matrix factorization trained with BPR (pairwise ranking loss), PyTorch
  4. Two-tower model: user tower (ID + age/gender/occupation) and item tower
     (ID + genres), trained with in-batch sampled softmax, PyTorch

Evaluation (no leakage): each user's LAST interaction in time is held out;
models train only on earlier interactions and rank ALL unseen items.
Metrics: HitRate@10 (=Recall@10 here), NDCG@10, MRR, catalog coverage@10,
bootstrap 95% CI on the best model's lift over the baseline.

Run in Google Colab: paste into a cell, press Shift+Enter (GPU optional).
"""

import os
import io
import time
import zipfile
import urllib.request
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 42
K = 10
np.random.seed(SEED)
torch.manual_seed(SEED)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
def load():
    if os.environ.get("SYNTHETIC_TEST") == "1":
        return synthetic()
    if not os.path.exists("ml-1m"):
        print("Downloading MovieLens-1M (~6 MB)...")
        data = urllib.request.urlopen(URL).read()
        zipfile.ZipFile(io.BytesIO(data)).extractall(".")
    r = pd.read_csv("ml-1m/ratings.dat", sep="::", engine="python",
                    names=["user", "item", "rating", "ts"])
    u = pd.read_csv("ml-1m/users.dat", sep="::", engine="python",
                    names=["user", "gender", "age", "occupation", "zip"])
    m = pd.read_csv("ml-1m/movies.dat", sep="::", engine="python",
                    names=["item", "title", "genres"], encoding="latin-1")
    return r, u, m


def synthetic(n_users=600, n_items=400):
    """Offline code test only. Never report these numbers."""
    rng = np.random.default_rng(0)
    taste = rng.normal(size=(n_users, 4))
    style = rng.normal(size=(n_items, 4))
    pop = rng.zipf(1.6, n_items).clip(1, 50)
    rows = []
    for uidx in range(n_users):
        s = taste[uidx] @ style.T + 0.3 * np.log(pop)
        p = np.exp(s - s.max()); p /= p.sum()
        items = rng.choice(n_items, size=int(rng.integers(20, 80)), replace=False, p=p)
        for t, i in enumerate(items):
            rows.append([uidx + 1, i + 1, 4, 1_000_000 + t * 100 + int(rng.integers(0, 50))])
    r = pd.DataFrame(rows, columns=["user", "item", "rating", "ts"])
    u = pd.DataFrame({"user": range(1, n_users + 1),
                      "gender": rng.choice(["M", "F"], n_users),
                      "age": rng.choice([18, 25, 35, 45], n_users),
                      "occupation": rng.integers(0, 20, n_users), "zip": "0"})
    g = ["Action", "Comedy", "Drama", "Horror", "Romance"]
    m = pd.DataFrame({"item": range(1, n_items + 1), "title": "x",
                      "genres": ["|".join(rng.choice(g, 2, replace=False)) for _ in range(n_items)]})
    return r, u, m


def split(r):
    r = r.sort_values(["user", "ts", "item"])
    uid = {v: i for i, v in enumerate(r["user"].unique())}
    iid = {v: i for i, v in enumerate(r["item"].unique())}
    r = r.assign(u=r["user"].map(uid), i=r["item"].map(iid))
    last = r.groupby("u").tail(1)
    train = r.drop(last.index)
    test = last.set_index("u")["i"]
    n_u, n_i = len(uid), len(iid)
    X = sp.csr_matrix((np.ones(len(train), dtype=np.float32),
                       (train["u"], train["i"])), shape=(n_u, n_i))
    print(f"Interactions: {len(r):,} | users: {n_u:,} | items: {n_i:,} | "
          f"density: {len(r) / (n_u * n_i):.2%}")
    print(f"Split: last interaction per user held out -> train {len(train):,}, "
          f"test {len(test):,}")
    return r, train, test, X, uid, iid


# ----------------------------------------------------------------------
# Evaluation: full-catalog ranking, seen items masked
# ----------------------------------------------------------------------
def evaluate(score_fn, X, test, name, batch=1024):
    n_u, n_i = X.shape
    ranks = np.empty(n_u, dtype=np.int64)
    recommended = set()
    for start in range(0, n_u, batch):
        users = np.arange(start, min(start + batch, n_u))
        S = np.asarray(score_fn(users), dtype=np.float64)
        seen = X[users]
        S[seen.nonzero()[0], seen.nonzero()[1]] = -np.inf
        tgt = test.loc[users].values
        tgt_s = S[np.arange(len(users)), tgt]
        ranks[users] = (S > tgt_s[:, None]).sum(1)          # 0 = top
        top = np.argpartition(-S, K, axis=1)[:, :K]
        recommended.update(top.ravel().tolist())
    hit = (ranks < K).astype(float)
    ndcg = np.where(ranks < K, 1 / np.log2(ranks + 2), 0.0)
    res = {"model": name, "HR@10": hit.mean(), "NDCG@10": ndcg.mean(),
           "MRR": (1 / (ranks + 1)).mean(), "coverage@10": len(recommended) / n_i}
    print(f"  {name:<34} HR@10 {res['HR@10']:.4f} | NDCG@10 {res['NDCG@10']:.4f} | "
          f"MRR {res['MRR']:.4f} | coverage {res['coverage@10']:.1%}")
    return res, hit, ndcg


# ----------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------
def popularity(X):
    pop = np.asarray(X.sum(0)).ravel()
    return lambda users: np.tile(pop, (len(users), 1))


def item_knn(X, k_neighbors=200):
    norms = np.sqrt(np.asarray(X.multiply(X).sum(0)).ravel()) + 1e-9
    Xn = X @ sp.diags(1 / norms)
    S = (Xn.T @ Xn).tocsr()
    S.setdiag(0)
    S.eliminate_zeros()
    # keep top-k neighbors per item
    S = S.tolil()
    for row in range(S.shape[0]):
        d = np.array(S.data[row])
        if len(d) > k_neighbors:
            keep = np.argsort(-d)[:k_neighbors]
            S.rows[row] = [S.rows[row][j] for j in sorted(keep)]
            S.data[row] = [S.data[row][j] for j in sorted(keep)]
    S = S.tocsr()
    return lambda users: (X[users] @ S).toarray()


class BPRMF(nn.Module):
    def __init__(self, n_u, n_i, d=64):
        super().__init__()
        self.U = nn.Embedding(n_u, d)
        self.I = nn.Embedding(n_i, d)
        self.b = nn.Embedding(n_i, 1)
        nn.init.normal_(self.U.weight, std=0.05)
        nn.init.normal_(self.I.weight, std=0.05)
        nn.init.zeros_(self.b.weight)

    def score(self, u, i):
        return (self.U(u) * self.I(i)).sum(-1) + self.b(i).squeeze(-1)


def train_bpr(train, n_u, n_i, X, epochs=20, bs=4096, lr=5e-3, reg=1e-5):
    m = BPRMF(n_u, n_i).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    us = torch.tensor(train["u"].values, device=DEV)
    pos = torch.tensor(train["i"].values, device=DEV)
    for ep in range(epochs):
        perm = torch.randperm(len(us), device=DEV)
        tot = 0.0
        for s in range(0, len(us), bs):
            idx = perm[s:s + bs]
            u, p = us[idx], pos[idx]
            n = torch.randint(0, n_i, (len(idx),), device=DEV)
            loss = -F.logsigmoid(m.score(u, p) - m.score(u, n)).mean()
            loss = loss + reg * (m.U(u).pow(2).sum() + m.I(p).pow(2).sum()
                                 + m.I(n).pow(2).sum()) / len(idx)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        if ep in (0, epochs - 1):
            print(f"    BPR epoch {ep + 1:>2}/{epochs}: loss {tot / len(us):.4f}")
    m.eval()

    def fn(users):
        with torch.no_grad():
            u = m.U(torch.tensor(users, device=DEV))
            return (u @ m.I.weight.T + m.b.weight.T).cpu().numpy()
    return fn


class TwoTower(nn.Module):
    def __init__(self, n_u, n_i, n_age, n_occ, n_genre, d=64):
        super().__init__()
        self.uid = nn.Embedding(n_u, d)
        self.age = nn.Embedding(n_age, 8)
        self.occ = nn.Embedding(n_occ, 8)
        self.gen = nn.Embedding(2, 4)
        self.user_mlp = nn.Sequential(nn.Linear(d + 20, 128), nn.ReLU(), nn.Linear(128, d))
        self.iid = nn.Embedding(n_i, d)
        self.genre = nn.Linear(n_genre, 16, bias=False)
        self.item_mlp = nn.Sequential(nn.Linear(d + 16, 128), nn.ReLU(), nn.Linear(128, d))
        self.log_t = nn.Parameter(torch.tensor(np.log(1 / 0.07), dtype=torch.float32))

    def user(self, u, age, occ, gen):
        x = torch.cat([self.uid(u), self.age(age), self.occ(occ), self.gen(gen)], -1)
        return F.normalize(self.user_mlp(x), dim=-1)

    def item(self, i, g):
        x = torch.cat([self.iid(i), self.genre(g)], -1)
        return F.normalize(self.item_mlp(x), dim=-1)


def train_two_tower(train, users_df, movies_df, uid, iid, n_u, n_i,
                    epochs=12, bs=2048, lr=2e-3):
    inv_u = {v: k for k, v in uid.items()}
    inv_i = {v: k for k, v in iid.items()}
    ud = users_df.set_index("user").loc[[inv_u[x] for x in range(n_u)]]
    age_codes = pd.Categorical(ud["age"]).codes
    occ_codes = pd.Categorical(ud["occupation"]).codes
    gen_codes = (ud["gender"] == "F").astype(int).values
    md = movies_df.set_index("item").reindex([inv_i[x] for x in range(n_i)])
    G = md["genres"].fillna("").str.get_dummies("|").values.astype(np.float32)

    A = torch.tensor(age_codes, dtype=torch.long, device=DEV)
    O = torch.tensor(occ_codes, dtype=torch.long, device=DEV)
    Gd = torch.tensor(gen_codes, dtype=torch.long, device=DEV)
    GT = torch.tensor(G, device=DEV)

    m = TwoTower(n_u, n_i, int(age_codes.max()) + 1, int(occ_codes.max()) + 1,
                 G.shape[1]).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-6)
    us = torch.tensor(train["u"].values, device=DEV)
    it = torch.tensor(train["i"].values, device=DEV)
    # log-popularity correction for in-batch negatives (sampling-bias correction)
    cnt = torch.bincount(it, minlength=n_i).float()
    logq = torch.log(cnt / cnt.sum() + 1e-12)
    for ep in range(epochs):
        perm = torch.randperm(len(us), device=DEV)
        tot = 0.0
        for s in range(0, len(us), bs):
            idx = perm[s:s + bs]
            u, i = us[idx], it[idx]
            ue = m.user(u, A[u], O[u], Gd[u])
            ie = m.item(i, GT[i])
            logits = (ue @ ie.T) * m.log_t.exp().clamp(max=100) - logq[i][None, :]
            loss = F.cross_entropy(logits, torch.arange(len(idx), device=DEV))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        if ep in (0, epochs - 1):
            print(f"    Two-tower epoch {ep + 1:>2}/{epochs}: loss {tot / len(us):.4f}")
    m.eval()
    with torch.no_grad():
        all_items = m.item(torch.arange(n_i, device=DEV), GT)

    def fn(users):
        with torch.no_grad():
            u = torch.tensor(users, device=DEV)
            return (m.user(u, A[u], O[u], Gd[u]) @ all_items.T).cpu().numpy()
    return fn, m, all_items


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    t0 = time.time()
    r, users_df, movies_df = load()
    r, train, test, X, uid, iid = split(r)
    n_u, n_i = X.shape
    print(f"Device: {DEV}\n\n=== Full-catalog ranking results (seen items masked) ===")

    results, hits, ndcgs = [], {}, {}
    for name, fn in [("1. Most-popular baseline", popularity(X)),
                     ("2. Item-item CF (cosine kNN)", item_knn(X))]:
        res, h, n = evaluate(fn, X, test, name)
        results.append(res); hits[name] = h; ndcgs[name] = n

    print("  Training BPR matrix factorization...")
    res, h, n = evaluate(train_bpr(train, n_u, n_i, X), X, test, "3. BPR matrix factorization")
    results.append(res); hits[res["model"]] = h; ndcgs[res["model"]] = n

    print("  Training two-tower model...")
    fn, m, item_emb = train_two_tower(train, users_df, movies_df, uid, iid, n_u, n_i)
    res, h, n = evaluate(fn, X, test, "4. Two-tower (IDs + user/item features)")
    results.append(res); hits[res["model"]] = h; ndcgs[res["model"]] = n

    df = pd.DataFrame(results).set_index("model")
    best = df["NDCG@10"].idxmax()
    base = "1. Most-popular baseline"
    rng = np.random.default_rng(SEED)
    diff = ndcgs[best] - ndcgs[base]
    boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    lift = df.loc[best, "NDCG@10"] / df.loc[base, "NDCG@10"] - 1
    hr_lift = df.loc[best, "HR@10"] / df.loc[base, "HR@10"] - 1

    print("\n=== Summary ===")
    print(df.round(4).to_string())
    print(f"\nBest model by NDCG@10: {best}")
    print(f"Lift over popularity: NDCG@10 {lift:+.1%}, HR@10 {hr_lift:+.1%}")
    print(f"Bootstrap 95% CI for NDCG@10 gain: [{lo:+.4f}, {hi:+.4f}] "
          f"({'significant' if lo > 0 else 'not significant'})")
    print(f"Coverage@10: baseline {df.loc[base, 'coverage@10']:.1%} -> best "
          f"{df.loc[best, 'coverage@10']:.1%} of catalog recommended")

    # Retrieval latency: score all items for one user with the two-tower model.
    with torch.no_grad():
        q = torch.randn(1, item_emb.shape[1], device=DEV)
        t = time.perf_counter()
        for _ in range(200):
            torch.topk(q @ item_emb.T, K)
        if DEV == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t) / 200 * 1000
    print(f"Two-tower retrieval: top-{K} over {n_i:,} items in {ms:.2f} ms per user")
    df.to_csv("recsys_results.csv")
    print(f"\nSaved recsys_results.csv | total runtime {time.time() - t0:.0f}s")
    if os.environ.get("SYNTHETIC_TEST") == "1":
        print("\n*** SYNTHETIC TEST DATA - do not use these numbers ***")


if __name__ == "__main__":
    main()
