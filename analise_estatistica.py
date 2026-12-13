"""Análise estatística pós-hoc sobre outputs/predicoes_teste.csv (gerado pelo notebook).
Uso:  python analise_estatistica.py predicoes_teste.csv
Calcula: IC 95% de Wilson para a acurácia; teste de McNemar exato (bilateral) entre pares de
modelos; bootstrap pareado (B=2000, seed=42) para a diferença de F1 macro; erros compartilhados.
"""
import sys
from math import comb, sqrt
import numpy as np, pandas as pd

df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "predicoes_teste.csv")
y = df["real"].to_numpy(); N = len(y)
M = {c: df[c].to_numpy() for c in df.columns if c not in ("idx", "texto", "real")}
ok = {m: p == y for m, p in M.items()}

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

def f1_macro(y, p, K=4):
    s = 0.0
    for k in range(K):
        tp = ((p == k) & (y == k)).sum(); fp = ((p == k) & (y != k)).sum(); fn = ((p != k) & (y == k)).sum()
        s += 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return s / K

def mcnemar_exact(a, b):
    n10 = int((ok[a] & ~ok[b]).sum()); n01 = int((~ok[a] & ok[b]).sum()); n = n10 + n01
    k = min(n10, n01)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return n10, n01, p

print("== Acurácia e IC 95% (Wilson) ==")
for m in M:
    lo, hi = wilson(int(ok[m].sum()), N); print(f"{m:30s} {ok[m].mean():.4f}  [{lo:.4f}, {hi:.4f}]")

pairs = [("DistilBERT Fine-Tuning", "DistilBERT-frozen + LogReg"), ("DistilBERT Fine-Tuning", "MiniLM + LogReg"),
         ("DistilBERT Fine-Tuning", "TF-IDF + LogReg"), ("MiniLM + LogReg", "TF-IDF + LogReg"),
         ("DistilBERT-frozen + LogReg", "MiniLM + LogReg"), ("MiniLM + RandomForest", "TF-IDF + RandomForest"),
         ("MiniLM + LogReg", "MiniLM + RandomForest"), ("TF-IDF + LogReg", "TF-IDF + RandomForest")]
rng = np.random.default_rng(42)
idxs = [rng.integers(0, N, N) for _ in range(2000)]
print("\n== McNemar exato e bootstrap pareado de ΔF1 macro (A − B) ==")
for a, b in pairs:
    n10, n01, p = mcnemar_exact(a, b)
    d = np.array([f1_macro(y[i], M[a][i]) - f1_macro(y[i], M[b][i]) for i in idxs])
    print(f"{a} − {b}: A certo/B errado={n10}, A errado/B certo={n01}, p={p:.3g}; "
          f"ΔF1={d.mean():+.4f} IC95%[{np.percentile(d,2.5):+.4f}, {np.percentile(d,97.5):+.4f}]")

print("\n== Erros compartilhados ==")
allwrong = np.all([~v for v in ok.values()], axis=0)
ft = "DistilBERT Fine-Tuning"
print("Erros do fine-tuning:", int((~ok[ft]).sum()), "| errados por todos os modelos:", int(allwrong.sum()))
others = [m for m in M if m != ft]
print("Só o FT erra:", int((~ok[ft] & np.all([ok[m] for m in others], axis=0)).sum()),
      "| só o FT acerta:", int((ok[ft] & np.all([~ok[m] for m in others], axis=0)).sum()))
