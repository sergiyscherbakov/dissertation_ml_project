"""Графова модель HGT для оцінки нового кандидата у браузері.

Навчає HGT тим самим конвеєром, що й вебінтерфейс (webapp/backend/pipeline.py, налаштування онлайн-версії),
і зберігає все, що потрібно браузеру, щоб без сервера порахувати відповідь навченої моделі для нової пари
кандидат — вакансія:

    hgt.json   ваги (проєкції типів вузлів, три шари HGT, голова), правила кодування ознак, довідники вузлів
    hgt.bin    стани вузлів графу після кожного шару (вхід наступного шару), ознаки записів для пошуку сусідів

Як рахує браузер. Нова пара стає новим вузлом-записом, кандидат — новим вузлом сутності. Запис отримує ребра
has / rev_has до вузла кандидата, вузла вакансії і вузлів значень (джерела, професійна група) та ребра similar
від k найближчих записів навчального графу. Стан графу навколо береться готовим з hgt.bin (вплив одного нового
ребра на вузли з десятками і тисячами сусідів нехтовно малий), а три шари уваги для нового запису і нового
кандидата рахуються повністю. Перевірка нижче: для наявних записів той самий локальний розрахунок дає ту саму
відповідь, що й PyTorch на всьому графі.

    python webapp/export_hgt.py data/real webapp/static_data
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "webapp" / "backend"))
import pipeline as pl  # noqa: E402
from profiling import col_kind  # noqa: E402
from readers import read_any  # noqa: E402

CONFIG = {"target": "match_label", "task": "classification", "epochs": 40, "hidden": 32, "heads": 4, "layers": 3,
          "knn": 6, "value_types": 3, "exclude": [], "ees_feature": True, "ees_map": None}
PCA_DIM = 24


def encode_spec(run, df_clean: pd.DataFrame, Xs: pd.DataFrame, ees_vals):
    """Правила, за якими конвеєр перетворив стовпці пари на ознаки (повторення стадії encode)."""
    feats = [c for c in df_clean.columns if c != run.target]
    cols = []
    X_parts = []
    for c in feats:
        k = col_kind(df_clean[c])
        if k == "datetime":
            raise ValueError("дати в парах не очікуються")
        if k in ("number", "bool"):
            cols.append({"col": c, "how": "num", "out": [c]})
            X_parts.append(df_clean[[c]].astype(float))
        else:
            s = df_clean[c].astype(str)
            if s.nunique() <= 30:
                oh = pd.get_dummies(s, prefix=c, dtype=float)
                cats = [n[len(c) + 1:] for n in oh.columns]
                cols.append({"col": c, "how": "onehot", "cats": cats, "out": list(oh.columns)})
                X_parts.append(oh)
            else:
                vc = s.value_counts(normalize=True)
                cols.append({"col": c, "how": "freq", "freq": {kk: float(v) for kk, v in vc.items()}, "out": [f"{c}__freq"]})
                X_parts.append(pd.DataFrame({f"{c}__freq": s.map(vc).astype(float)}))
    X = pd.concat(X_parts, axis=1).replace([np.inf, -np.inf], np.nan).fillna(0)
    mu, sd = X.mean(), X.std().replace(0, 1)
    Z = ((X - mu) / sd).astype(np.float32)
    names = list(X.columns)
    assert names == [n for n in Xs.columns if n != "EES"], "порядок ознак не збігся з конвеєром"
    assert np.allclose(Z.values, Xs[names].values, atol=1e-5)
    e = ees_vals["ees"]
    spec = {"columns": cols, "names": names + ["EES"], "mu": [float(mu[n]) for n in names], "sd": [float(sd[n]) for n in names],
            "ees_mu": float(e.mean()), "ees_sd": float(e.std() or 1)}
    z = (e - spec["ees_mu"]) / spec["ees_sd"]
    assert np.allclose(z.values.astype(np.float32), Xs["EES"].values, atol=1e-5)
    return spec


def main(src: Path, out: Path):
    import torch

    parts = read_any("pairs.csv", (src / "pairs.csv").read_bytes())
    part = parts[0]
    print("таблиця", part.name, part.df.shape)
    run = pl.Run("export", part, CONFIG)
    df, Xs, fnames, graph_cols, entities, ees_vals = pl._common_prefix(run)
    medians = {}
    raw = part.df.loc[~part.df.astype(str).duplicated()]
    raw = raw[raw[run.target].notna()]
    for x in run.result["clean"]["imputed"]:
        c = x["column"]
        medians[c] = float(pd.to_numeric(raw[c], errors="coerce").median()) if x["method"] == "медіана" else str(raw[c].mode(dropna=True).iloc[0])
    spec = encode_spec(run, df.drop(columns=[]), Xs, ees_vals)
    spec["fill"] = medians

    # далі те саме, що _supervised: мітка, підвибірка, розбиття, граф, навчання
    from sklearn.model_selection import train_test_split
    y_str = df[run.target].astype(str)
    classes = sorted(y_str.unique().tolist(), key=lambda v: (len(v), v))
    y = y_str.map({c: i for i, c in enumerate(classes)}).values.astype(int)
    if len(df) > pl.GNN_MAX_ROWS:
        sel = np.sort(np.random.RandomState(42).choice(len(df), pl.GNN_MAX_ROWS, replace=False))
        df, Xs, entities, y = df.iloc[sel].reset_index(drop=True), Xs.iloc[sel].reset_index(drop=True), entities.iloc[sel].reset_index(drop=True), y[sel]
    X = Xs.values
    idx = np.arange(len(X))
    tr, te = train_test_split(idx, test_size=0.15, random_state=42, stratify=y)
    tr, va = train_test_split(tr, test_size=0.15 / 0.85, random_state=42, stratify=y[tr])
    torch.manual_seed(42)
    g = pl._build_graph(run, df, X, graph_cols, entities)
    gnn = pl._train_gnn(run, g, X, y, tr, va, te, "classification", classes)
    print("HGT на тесті", {k: round(v, 4) for k, v in gnn["test"].items()})
    model = gnn["model"].eval()
    data = g["data"]
    xd, ei = data.x_dict, data.edge_index_dict
    for c in model.convs:
        c.capture = True

    # стани всіх вузлів на вході кожного шару
    with torch.no_grad():
        h = {k: torch.relu(model.proj[k](v)) for k, v in xd.items()}
        states = [h]
        for conv in model.convs:
            h2 = conv(h, ei)
            h = {k: torch.relu(h2[k]) if h2.get(k) is not None else h[k] for k in h}
            states.append(h)
        logits = model.head(torch.cat([h["record"], xd["record"]], 1)).squeeze(-1)
        ref = torch.sigmoid(logits).numpy()
    assert np.allclose(ref, gnn["all_proba"][:, 1], atol=1e-5)

    node_types = list(data.node_types)
    edge_types = list(data.metadata()[1])
    H, D, F = model.convs[0].heads, model.convs[0].out_channels // model.convs[0].heads, model.convs[0].out_channels
    sd = {k: v.detach().numpy().astype(np.float64) for k, v in model.state_dict().items()}

    def lin(prefix):
        return {"w": sd[prefix + ".weight"].tolist(), "b": sd[prefix + ".bias"].tolist()}

    layers = []
    for li, conv in enumerate(model.convs):
        p = f"convs.{li}."
        E = len(edge_types)
        krel = sd[p + "k_rel.weight"]  # [H*E, D, D], x @ W
        vrel = sd[p + "v_rel.weight"]
        layers.append({
            "kqv": {nt: lin(p + f"kqv_lin.lins.{nt}") for nt in node_types},
            "out": {nt: lin(p + f"out_lin.lins.{nt}") for nt in node_types},
            "skip": {nt: float(sd[p + f"skip.{nt}"][0]) for nt in node_types},
            "rel": {"__".join(et): {"k": [krel[hh * E + ei_].tolist() for hh in range(H)],
                                    "v": [vrel[hh * E + ei_].tolist() for hh in range(H)],
                                    "p": sd[p + "p_rel." + "__".join(et)][0].tolist()} for ei_, et in enumerate(edge_types)},
        })

    # ───── перевірка: локальний розрахунок (як у браузері) для наявних записів дає відповідь PyTorch ─────
    st = [{k: v.numpy().astype(np.float64) for k, v in s.items()} for s in states]
    erf = np.vectorize(math.erf)
    gelu = lambda x: 0.5 * x * (1 + erf(x / math.sqrt(2)))
    W = lambda d, x: x @ np.array(d["w"]).T + np.array(d["b"])

    sim = ei[("record", "similar", "record")].numpy()
    in_sim = {}
    for s_, d_ in sim.T:
        in_sim.setdefault(int(d_), []).append(int(s_))
    rec_links = {nt: data["record", "has", nt].edge_index.numpy()[1] for nt in node_types if nt != "record"}

    def layer_record(L, li, h_rec, nbrs, nt_dst="record"):
        """Новий стан вузла типу nt_dst: nbrs — список (тип ребра, стан джерела, тип джерела)."""
        q = W(L["kqv"][nt_dst], h_rec)[F:2 * F].reshape(H, D)
        ks, vs, ps = [], [], []
        for et, hs, nt in nbrs:
            kqv = W(L["kqv"][nt], hs)
            k, v = kqv[:F].reshape(H, D), kqv[2 * F:].reshape(H, D)
            R = L["rel"][et]
            ks.append(np.stack([k[hh] @ np.array(R["k"][hh]) for hh in range(H)]))
            vs.append(np.stack([v[hh] @ np.array(R["v"][hh]) for hh in range(H)]))
            ps.append(np.array(R["p"]))
        ks, vs, ps = np.stack(ks), np.stack(vs), np.stack(ps)
        a = (ks * q[None]).sum(-1) * ps / math.sqrt(D)
        a = np.exp(a - a.max(0)); a = a / a.sum(0)
        o = (vs * a[..., None]).sum(0).reshape(F)
        o = W(L["out"][nt_dst], gelu(o))
        s = 1 / (1 + math.exp(-L["skip"][nt_dst]))
        return np.maximum(s * o + (1 - s) * h_rec, 0), a

    def head(h_rec, x):
        z = np.concatenate([h_rec, x])
        z = gelu(W({"w": sd["head.0.weight"], "b": sd["head.0.bias"]}, z))
        z = W({"w": sd["head.3.weight"], "b": sd["head.3.bias"]}, z)
        return 1 / (1 + math.exp(-z[0]))

    worst = 0.0
    for r in list(te[:40]):
        hr = st[0]["record"][r]
        for li, L in enumerate(layers):
            nb = [("__".join((nt, "rev_has", "record")), st[li][nt][rec_links[nt][r]], nt) for nt in node_types if nt != "record"]
            nb += [("record__similar__record", st[li]["record"][j], "record") for j in in_sim.get(r, [])]
            hr, _ = layer_record(L, li, st[li]["record"][r], nb)
            assert np.allclose(hr, st[li + 1]["record"][r], atol=1e-4), (r, li, np.abs(hr - st[li + 1]["record"][r]).max())
        worst = max(worst, abs(head(hr, X[r]) - ref[r]))
    print("локальний розрахунок проти PyTorch, найбільша різниця ймовірності", worst)
    assert worst < 1e-4

    # ───── файли для браузера ─────
    ent = {nt: g["names"][nt] for nt in node_types if nt != "record"}
    rec_nodes = {nt: rec_links[nt].tolist() for nt in node_types if nt != "record"}
    # ознаки записів для пошуку сусідів: int8 з масштабом на стовпець + PCA для попереднього відбору
    Xf = X.astype(np.float64)
    scale = np.maximum(np.abs(Xf).max(0), 1e-6) / 127.0
    Xq = np.clip(np.round(Xf / scale), -127, 127).astype(np.int8)
    mean = Xf.mean(0)
    U, S, Vt = np.linalg.svd(Xf - mean, full_matrices=False)
    P = Vt[:PCA_DIM]
    Xp = ((Xf - mean) @ P.T).astype(np.float32)
    print("PCA", PCA_DIM, "частка дисперсії", round(float((S[:PCA_DIM] ** 2).sum() / (S ** 2).sum()), 3))
    blobs, offset = [], 0
    layout = {}

    def add(name, arr, dtype):
        nonlocal offset
        b = np.ascontiguousarray(arr.astype(dtype)).tobytes()
        pad = (-len(b)) % 8
        layout[name] = {"offset": offset, "dtype": np.dtype(dtype).name, "shape": list(arr.shape)}
        blobs.append(b + b"\0" * pad)
        offset += len(b) + pad

    for li in range(3):
        for nt in node_types:
            add(f"h{li}.{nt}", st[li][nt], np.float16 if nt == "record" else np.float32)
    add("xq", Xq, np.int8)
    add("xp", Xp, np.float32)

    # перевірка пошуку сусідів у тому вигляді, як у браузері: PCA-відбір 256 + точний перерахунок за int8
    from sklearn.neighbors import NearestNeighbors
    k = int(run.config["knn"])
    nnb = NearestNeighbors(n_neighbors=k).fit(Xf)
    probe = np.random.RandomState(1).choice(len(Xf), 200, replace=False)
    hit = 0
    for r in probe:
        x = Xf[r] + np.random.RandomState(r).normal(0, 0.05, Xf.shape[1])
        exact = set(nnb.kneighbors(x[None], k)[1][0].tolist())
        xp = (x - mean) @ P.T
        cand = np.argsort(((Xp - xp) ** 2).sum(1))[:256]
        xqv = Xq[cand].astype(np.float64) * scale
        mine = cand[np.argsort(((xqv - x) ** 2).sum(1))[:k]]
        hit += len(exact & set(mine.tolist()))
    print("збіг сусідів з точним пошуком", round(hit / (200 * k), 3))

    meta = {
        "model": "HGT", "metrics": {k2: round(float(v), 4) for k2, v in gnn["test"].items()},
        "best_epoch": gnn["best_epoch"], "params": gnn["params"], "hidden": F, "heads": H, "dim": D, "knn": k, "records": int(len(X)),
        "train_pairs": int(len(tr)), "test_pairs": int(len(te)),
        "node_types": node_types, "edge_types": ["__".join(et) for et in edge_types],
        "proj": {nt: lin(f"proj.{nt}") for nt in node_types},
        "x_dim": {nt: int(xd[nt].shape[1]) for nt in node_types},
        "layers": layers,
        "head": [{"w": sd["head.0.weight"].tolist(), "b": sd["head.0.bias"].tolist()}, {"w": sd["head.3.weight"].tolist(), "b": sd["head.3.bias"].tolist()}],
        "encode": spec, "entities": ent, "record_links": rec_nodes,
        "record_labels": {"y": y.tolist()},
        "knn_index": {"scale": scale.tolist(), "mean": mean.tolist(), "pca": P.tolist(), "prefilter": 256},
        "bin": layout,
    }

    def rnd(o):
        if isinstance(o, float):
            return float(f"{o:.7g}")
        if isinstance(o, list):
            return [rnd(v) for v in o]
        if isinstance(o, dict):
            return {kk: rnd(v) for kk, v in o.items()}
        return o
    out.mkdir(parents=True, exist_ok=True)
    (out / "hgt.json").write_text(json.dumps(rnd(meta), ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    (out / "hgt.bin").write_bytes(b"".join(blobs))
    # контрольні приклади для перевірки браузерного коду (webapp/frontend/scripts/check_hgt.ts):
    # наявні записи з їхніми сусідами і ті самі записи, де кандидат — новий вузол (як для анкети)
    def fresh_candidate(r):
        nt_c = "e_candidate_id"
        hc = np.maximum(W(meta["proj"][nt_c], np.zeros(int(xd[nt_c].shape[1]))), 0)
        hr = st[0]["record"][r]
        for li, L in enumerate(layers):
            nb = [("__".join((nt, "rev_has", "record")), hc if nt == nt_c else st[li][nt][rec_links[nt][r]], nt) for nt in node_types if nt != "record"]
            nb += [("record__similar__record", st[li]["record"][j], "record") for j in in_sim.get(r, [])]
            hr2, _ = layer_record(L, li, hr, nb)
            hc, _ = layer_record(L, li, hc, [("record__has__" + nt_c, hr, "record")], nt_c)
            hr = hr2
        return head(hr, X[r])
    checks = []
    for r in list(te[:10]):
        checks.append({"record": int(r), "x": X[r].astype(float).tolist(), "nb": in_sim.get(int(r), []), "p": float(ref[r]),
                       "p_new_candidate": float(fresh_candidate(r))})
    (out.parent / "hgt_checks.json").write_text(json.dumps(checks), encoding="utf-8")
    print("збережено hgt.json", round((out / "hgt.json").stat().st_size / 1e6, 2), "МБ, hgt.bin", round((out / "hgt.bin").stat().st_size / 1e6, 2), "МБ")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
