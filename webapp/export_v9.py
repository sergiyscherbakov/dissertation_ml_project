"""Schema GNN v9 для презентаційного майстра у браузері.

Будує граф v9 тим самим кодом (scripts/train_gat_hetero_v9.py), завантажує ваги models/gat/gat_schema_v9_webapp.pth
(webapp/train_v9.py) і зберігає в v9.json усе, що показує і рахує майстер:

    схема графу      типи вузлів (кількість, ознаки, походження) і типи ребер (кількість, таблиця бази даних)
    вхід             42 стовпці пар + 16 ознак person_rich_features, μ і σ стандартизації (за навчальною вибіркою)
    вузли            назви довідникових вузлів, ребра кожного кандидата і кожної вакансії
    увага            ваги уваги на кожному вхідному ребрі кандидата і вакансії, для 3 шарів (середнє за 4 головами)
    ваги для браузера  гілка кандидата: проєкція, 3 шари HGTConv (запит, вихід, пропуск, LayerNorm),
                       готові ключі й значення сусідів кандидата на кожному шарі, вектори вакансій після 3 шарів,
                       гібридний класифікатор 296 → 256 → 64 → 1

Кандидата з анкети браузер рахує так само, як PyTorch рахує вузол person: сусіди кандидата (навички, організації,
мова, країна, спеціальність, посада, продукт) мають сотні й тисячі інших сусідів, тому їхній стан береться готовим.
Для наявних кандидатів це збігається з PyTorch точно (перевірка нижче).

    python webapp/export_v9.py webapp/static_data
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "webapp"))
sys.path.insert(0, str(ROOT / "scripts"))
import train_gat_hetero_v9 as v9  # noqa: E402
from train_v9 import CKPT, load_data, make_model  # noqa: E402

EDGE_TABLE = {
    "has_skill": "person_skill", "requires_skill": "vacancy_skill", "in_category": "skill.CategoryID",
    "parent_of": "ієрархія категорій", "posted_by": "job_vacancy", "worked_at": "experience", "speaks": "person_language",
    "based_in": "organization_location", "from_country": "person_contact", "studied": "education_document",
    "accredits": "accreditation", "covers": "відповідність спеціальностей", "has_position": "job_vacancy",
    "targets_position": "salary_rate", "contributes_to": "product_participant", "produces": "product",
}
REV = {"rev_has_skill": "has_skill", "rev_req_skill": "requires_skill", "has_skill_type": "in_category", "rev_posted": "posted_by",
       "rev_worked": "worked_at", "spoken_by": "speaks", "hosts_org": "based_in", "has_citizen": "from_country", "enrolled": "studied",
       "accredited_by": "accredits", "covered_by": "covers", "position_in": "has_position", "targeted_by": "targets_position",
       "has_contributor": "contributes_to", "produced_by": "produces"}
ORG_TYPE = {1: "продуктова", 2: "аутсорсинг", 3: "сервісна"}   # scripts/generate_synthetic.py, у графі тип − 1
ORG_SIZE = {1: "мала", 2: "середня", 3: "велика"}


def gelu(x):
    return 0.5 * x * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))


def ln(x, w, b, eps=1e-5):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


def main(out: Path):
    tr_df, va_df, te_df = load_data()
    graph, splits, metadata = v9.build_hetero_graph_v9(tr_df, va_df, te_df)
    model = make_model(graph, metadata)
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    sd = {k: v.detach().numpy().astype(np.float64) for k, v in model.state_dict().items()}
    node_types, edge_types = metadata
    E = len(edge_types)
    H, F = 4, 128
    D = F // H

    # ───── власний прямий прохід (numpy), перевірений проти PyTorch; з нього беруться ваги уваги ─────
    ei = {et: graph[et].edge_index.numpy() for et in edge_types if graph[et].edge_index.numel() > 0}
    lin = lambda p, x: x @ sd[p + ".weight"].T + sd[p + ".bias"]
    x0 = {}
    for nt in node_types:
        if nt == "skill":
            x0[nt] = sd["projections.skill.weight"].copy()
        else:
            p = f"projections.{nt}"
            x0[nt] = gelu(ln(lin(p + ".0", graph[nt].x.numpy().astype(np.float64)), sd[p + ".1.weight"], sd[p + ".1.bias"]))
    xs = [x0]
    att = []      # att[layer][edge type] = вага уваги кожного ребра (середнє за головами)
    kv = []       # kv[layer][edge type] = (k', v') кожного вузла-джерела після матриць типу ребра
    x = x0
    for li in range(3):
        p = f"convs.{li}."
        kqv = {nt: lin(p + f"kqv_lin.lins.{nt}", x[nt]) for nt in node_types}
        K = {nt: kqv[nt][:, :F].reshape(-1, H, D) for nt in node_types}
        Q = {nt: kqv[nt][:, F:2 * F].reshape(-1, H, D) for nt in node_types}
        V = {nt: kqv[nt][:, 2 * F:].reshape(-1, H, D) for nt in node_types}
        logits, vals, dsts = {}, {}, {}
        kvl = {}
        for et, e in ei.items():
            s_t, _, d_t = et
            idx = v9_index = edge_types.index(et)
            kr = np.stack([sd[p + "k_rel.weight"][h * E + idx] for h in range(H)])   # [H, D, D]
            vr = np.stack([sd[p + "v_rel.weight"][h * E + idx] for h in range(H)])
            ks = np.einsum("nhd,hde->nhe", K[s_t], kr)
            vs = np.einsum("nhd,hde->nhe", V[s_t], vr)
            kvl[et] = (ks, vs)
            pr = sd[p + "p_rel." + "__".join(et)][0]
            logits[et] = (Q[d_t][e[1]] * ks[e[0]]).sum(-1) * pr / math.sqrt(D)
            vals[et] = vs[e[0]]
            dsts[et] = e[1]
            del v9_index
        kv.append(kvl)
        # softmax за всіма вхідними ребрами вузла-отримувача (усіх типів)
        agg = {nt: np.zeros((len(x[nt]), H, D)) for nt in node_types}
        mx = {nt: np.full((len(x[nt]), H), -np.inf) for nt in node_types}
        for et in ei:
            np.maximum.at(mx[et[2]], dsts[et], logits[et])
        den = {nt: np.zeros((len(x[nt]), H)) for nt in node_types}
        ex = {}
        for et in ei:
            ex[et] = np.exp(logits[et] - mx[et[2]][dsts[et]])
            np.add.at(den[et[2]], dsts[et], ex[et])
        la = {}
        for et in ei:
            a = ex[et] / den[et[2]][dsts[et]]
            la[et] = a.mean(1)
            np.add.at(agg[et[2]], dsts[et], vals[et] * a[..., None])
        att.append(la)
        recv = {et[2] for et in ei}
        xn = {}
        for nt in node_types:
            if nt not in recv:
                xn[nt] = x[nt]
                continue
            o = lin(p + f"out_lin.lins.{nt}", gelu(agg[nt].reshape(-1, F)))
            s = 1 / (1 + math.exp(-sd[p + f"skip.{nt}"][0]))
            h = s * o + (1 - s) * x[nt]
            xn[nt] = gelu(ln(h + x[nt], sd[f"norms.{li}.{nt}.weight"], sd[f"norms.{li}.{nt}.bias"]))
        x = xn
        xs.append(x)
    with torch.no_grad():
        ref = model.encode(graph, torch.device("cpu"))
    for nt in node_types:
        assert np.allclose(ref[nt].numpy(), x[nt], atol=1e-4), (nt, np.abs(ref[nt].numpy() - x[nt]).max())

    def clf(z):
        h = gelu(ln(lin("classifier.0", z), sd["classifier.1.weight"], sd["classifier.1.bias"]))
        h = gelu(lin("classifier.4", h))
        return lin("classifier.7", h)[..., 0]

    pi_all = torch.cat([splits[s][0] for s in ("train", "val", "test")]).numpy()
    vi_all = torch.cat([splits[s][1] for s in ("train", "val", "test")]).numpy()
    y_all = torch.cat([splits[s][2] for s in ("train", "val", "test")]).numpy().astype(int)
    px, vx = graph["person"].x.numpy().astype(np.float64), graph["vacancy"].x.numpy().astype(np.float64)
    z = np.concatenate([x["person"][pi_all], x["vacancy"][vi_all], px[pi_all], vx[vi_all]], 1)
    logit = clf(z)
    with torch.no_grad():
        tl = model(graph, torch.device("cpu"), torch.tensor(pi_all), torch.tensor(vi_all)).numpy()[:, 0]
    assert np.allclose(tl, logit, atol=1e-4)
    prob = 1 / (1 + np.exp(-logit))
    n_tr, n_va = len(tr_df), len(va_df)
    split = np.array(["train"] * n_tr + ["val"] * n_va + ["test"] * len(te_df))
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
    te = split == "test"
    test = {"auc_roc": roc_auc_score(y_all[te], prob[te]), "f1": f1_score(y_all[te], prob[te] >= .5),
            "accuracy": accuracy_score(y_all[te], prob[te] >= .5), "precision": precision_score(y_all[te], prob[te] >= .5),
            "recall": recall_score(y_all[te], prob[te] >= .5)}
    print("тест", {k: round(v, 4) for k, v in test.items()})

    # ───── перевірка гілки кандидата, як її рахує браузер: сусіди з готовим станом ─────
    in_person = [et for et in ei if et[2] == "person"]
    nbr = {et: {} for et in in_person}
    for et in in_person:
        for s_, d_ in ei[et].T:
            nbr[et].setdefault(int(d_), []).append(int(s_))

    def person_path(xp, links):
        h = gelu(ln(lin("projections.person.0", xp), sd["projections.person.1.weight"], sd["projections.person.1.bias"]))
        for li in range(3):
            p = f"convs.{li}."
            q = lin(p + "kqv_lin.lins.person", h)[F:2 * F].reshape(H, D)
            ks, vs, ps = [], [], []
            for et in in_person:
                for s_ in links.get(et, []):
                    kk, vv = kv[li][et]
                    ks.append(kk[s_]); vs.append(vv[s_]); ps.append(sd[p + "p_rel." + "__".join(et)][0])
            ks, vs, ps = np.stack(ks), np.stack(vs), np.stack(ps)
            a = (ks * q[None]).sum(-1) * ps / math.sqrt(D)
            a = np.exp(a - a.max(0)); a /= a.sum(0)
            o = lin(p + "out_lin.lins.person", gelu((vs * a[..., None]).sum(0).reshape(F)))
            s = 1 / (1 + math.exp(-sd[p + "skip.person"][0]))
            h = gelu(ln(s * o + (1 - s) * h + h, sd[f"norms.{li}.person.weight"], sd[f"norms.{li}.person.bias"]))
        return h

    for ci in range(0, len(px), 97):
        links = {et: nbr[et].get(ci, []) for et in in_person}
        assert np.allclose(person_path(px[ci], links), x["person"][ci], atol=1e-4), ci
    print("гілка кандидата збігається з PyTorch")

    # ───── довідники і зміст ─────
    all_df = __import__("pandas").concat([tr_df, va_df, te_df], ignore_index=True)
    cands = sorted(all_df["candidate_id"].unique())
    vacs = sorted(all_df["vacancy_id"].unique())
    vac_cols = ["vacancy_company_type", "vacancy_company_size"]
    org_keys = all_df[vac_cols].drop_duplicates().values
    names = {
        "skill": v9.ALL_SQL_SKILLS, "skill_category": v9.SKILL_CATEGORIES, "language": v9.LANGUAGES, "country": v9.COUNTRIES,
        "specialty": [f"{c} {n}" for c, n in v9.SPECIALTIES], "job_position": v9.JOB_POSITIONS, "product": v9.PRODUCT_TYPES,
        "org": [f"{ORG_TYPE[int(t)]}, {ORG_SIZE[int(s)]}" for t, s in org_keys],
    }
    p_cols = [c for c in v9.PERSON_BASE_COLS if c in all_df.columns]
    v_cols = [c for c in v9.VACANCY_BASE_COLS if c in all_df.columns]
    from sklearn.preprocessing import StandardScaler
    sp = StandardScaler().fit(all_df[p_cols].fillna(0).values.astype(np.float32)[:n_tr])
    sv = StandardScaler().fit(all_df[v_cols].fillna(0).values.astype(np.float32)[:n_tr])

    schema_nodes = []
    origin = {"person": "неповторні candidate_id у 10 000 парах", "vacancy": "неповторні vacancy_id у 10 000 парах",
              "skill": "довідник навичок skill", "skill_category": "довідник категорій skill_category", "org": "поєднання типу і розміру компанії",
              "language": "довідник мов", "country": "довідник країн", "specialty": "спеціальності 113, 121–124, 126, 151",
              "job_position": "посади Junior … Director", "product": "типи продуктів"}
    for nt in node_types:
        n = v9.NUM_SKILLS if nt == "skill" else int(graph[nt].x.shape[0])
        schema_nodes.append({"type": nt, "count": n, "features": int(v9.NUM_SKILLS if nt == "skill" else graph[nt].x.shape[1]),
                             "origin": origin.get(nt, ""), "embedding": nt == "skill"})
    schema_edges = []
    for et, e in ei.items():
        rel = et[1]
        schema_edges.append({"src": et[0], "rel": rel, "dst": et[2], "count": int(e.shape[1]), "reverse": rel in REV,
                             "table": EDGE_TABLE.get(REV.get(rel, rel), "")})

    # ребра і увага кожного кандидата й вакансії (вхідні ребра, 3 шари)
    def incoming(nt_dst):
        res = {}
        for et, e in ei.items():
            if et[2] != nt_dst:
                continue
            for j, (s_, d_) in enumerate(e.T):
                res.setdefault(int(d_), []).append([edge_types.index(et), int(s_)] + [round(float(att[li][et][j]), 4) for li in range(3)])
        return res
    inc_p, inc_v = incoming("person"), incoming("vacancy")

    def rnd(a, nd=5):
        return np.round(np.asarray(a, dtype=np.float64), nd).tolist()

    # усі пари з прогнозом (для таблиці прикладів і матриці помилок)
    pairs = [[int(pi_all[i]), int(vi_all[i]), int(y_all[i]), round(float(prob[i]), 4), {"train": 0, "val": 1, "test": 2}[split[i]]]
             for i in range(len(pi_all))]
    rawp = all_df.drop_duplicates("candidate_id").set_index("candidate_id").loc[cands]
    rawv = all_df.drop_duplicates("vacancy_id").set_index("vacancy_id").loc[vacs]
    skill_cols_c = [f"candidate_skill_{s}" for s in v9.CSV_CAND_SKILLS]
    skill_cols_v = [f"vacancy_skill_{s}" for s in v9.CSV_VAC_SKILLS]
    pairs_extra = all_df[["match_score"]].round(3).values[:, 0].tolist()

    # ваги гілки кандидата для браузера
    def L(p):
        return {"w": rnd(sd[p + ".weight"], 6), "b": rnd(sd[p + ".bias"], 6)}
    layers = []
    for li in range(3):
        p = f"convs.{li}."
        q = sd[p + "kqv_lin.lins.person.weight"][F:2 * F]
        qb = sd[p + "kqv_lin.lins.person.bias"][F:2 * F]
        layers.append({
            "q": {"w": rnd(q, 6), "b": rnd(qb, 6)}, "out": L(p + "out_lin.lins.person"),
            "skip": float(sd[p + "skip.person"][0]), "norm": {"w": rnd(sd[f"norms.{li}.person.weight"], 6), "b": rnd(sd[f"norms.{li}.person.bias"], 6)},
            "nbr": {"__".join(et): {"k": rnd(kv[li][et][0].reshape(len(kv[li][et][0]), -1), 5), "v": rnd(kv[li][et][1].reshape(len(kv[li][et][1]), -1), 5),
                                    "p": rnd(sd[p + "p_rel." + "__".join(et)][0], 6)} for et in in_person},
        })
    meta = {
        "model": "Schema GNN v9", "seed": int(ck.get("seed", 42)), "best_epoch": int(ck["epoch"]), "val_auc": round(float(ck["val_auc"]), 4),
        "n_params": int(sum(v.size for v in sd.values() if True)), "test": {k: round(float(v), 4) for k, v in test.items()},
        "hidden": F, "heads": H,
        "schema": {"nodes": schema_nodes, "edges": schema_edges, "total_nodes": int(sum(n["count"] for n in schema_nodes)),
                   "total_edges": int(sum(e["count"] for e in schema_edges))},
        "edge_types": ["__".join(et) for et in edge_types],
        "names": names, "candidates": cands, "vacancies": vacs,
        "person_cols": p_cols, "vacancy_cols": v_cols,
        "person_mu": rnd(sp.mean_, 6), "person_sd": rnd(sp.scale_, 6), "vacancy_mu": rnd(sv.mean_, 6), "vacancy_sd": rnd(sv.scale_, 6),
        "person_raw": rnd(rawp[p_cols].fillna(0).values, 4), "vacancy_raw": rnd(rawv[v_cols].fillna(0).values, 4),
        "person_skills": rawp[skill_cols_c].fillna(0).astype(int).values.tolist(), "vacancy_skills": rawv[skill_cols_v].fillna(0).astype(int).values.tolist(),
        "cand_skill_cols": v9.CSV_CAND_SKILLS, "vac_skill_cols": v9.CSV_VAC_SKILLS, "skill_to_node": v9.CSV_SKILL_TO_SQL_IDX,
        "edu_to_specialty": {str(k): v for k, v in v9.EDU_LEVEL_TO_SPECIALTY.items()},
        "inc_person": [inc_p.get(i, []) for i in range(len(cands))], "inc_vacancy": [inc_v.get(i, []) for i in range(len(vacs))],
        "pairs": pairs, "match_score": pairs_extra,
        "vacancy_emb": rnd(x["vacancy"], 5),
        "proj": {"lin": L("projections.person.0"), "norm": {"w": rnd(sd["projections.person.1.weight"], 6), "b": rnd(sd["projections.person.1.bias"], 6)}},
        "layers": layers,
        "classifier": [L("classifier.0"), {"w": rnd(sd["classifier.1.weight"], 6), "b": rnd(sd["classifier.1.bias"], 6)}, L("classifier.4"), L("classifier.7")],
        "person_in_edges": ["__".join(et) for et in in_person],
    }
    meta["n_params"] = int(sum(p.numel() for p in model.parameters()))
    blocks = {"projections": "projections.", "conv1": "convs.0.", "conv2": "convs.1.", "conv3": "convs.2.", "norms": "norms.", "classifier": "classifier."}
    meta["params_by_block"] = {k: int(sum(p.numel() for n, p in model.named_parameters() if n.startswith(pre))) for k, pre in blocks.items()}
    hist = ROOT / "webapp" / "v9_train.json"
    if hist.exists():
        h = json.loads(hist.read_text(encoding="utf-8"))
        meta["history"] = h["epochs"]
        meta["train_seconds"] = h.get("seconds")
        meta["max_epochs"] = h.get("stopped_at", len(h["epochs"]))
        log = ROOT / "webapp" / "train_v9_200.log"   # рядки таблиці епох: | епоха | ... | час епохи, с |
        if log.exists() and any("sec" not in e for e in meta["history"]):
            sec = {}
            for row_ in log.read_text(encoding="utf-8").splitlines():
                c = [x.strip() for x in row_.strip().strip("|").split("|")]
                if len(c) == 7 and c[0].isdigit():
                    sec[int(c[0])] = float(c[6])
            for e in meta["history"]:
                e.setdefault("sec", sec.get(e["epoch"]))
    # вектори ознак довідникових вузлів (вхід проєкцій) і ознаки організацій до стандартизації
    meta["node_x"] = {nt: rnd(graph[nt].x.numpy(), 4) for nt in ("skill_category", "org", "language", "country", "specialty", "job_position", "product")}
    meta["org_keys"] = [[int(t), int(s_)] for t, s_ in org_keys]
    # записи досвіду, з яких обчислено candidate_ees_score (scripts/export_candidate_experience.py)
    ex = __import__("pandas").read_csv(ROOT / "data" / "processed" / "tabular" / "candidate_experience.csv")
    by = {cid: [] for cid in cands}
    for r in ex.itertuples(index=False):
        by[r.candidate_id].append([0 if r.experience_type == "internship" else 1, int(r.duration_months), round(float(r.years_ago), 6)])
    meta["experience"] = [by[c] for c in cands]
    meta["skill_to_cat"] = list(v9.SKILL_TO_CAT_IDX)
    meta["cat_parent"] = [list(e) for e in v9.CAT_PARENT_EDGES]
    meta["split"] = {"train": n_tr, "val": n_va, "test": int(len(te_df)), "pos_share": round(float(y_all.mean()), 4)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "v9.json").write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    # контрольні приклади для перевірки браузерного коду
    checks = [{"pair": int(i), "p": float(prob[i])} for i in np.where(te)[0][:12]]
    (ROOT / "webapp" / "v9_checks.json").write_text(json.dumps(checks), encoding="utf-8")
    print("збережено v9.json", round((out / "v9.json").stat().st_size / 1e6, 2), "МБ")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
