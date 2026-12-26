"""Tous les protocoles, sur les mêmes essais préparés.

Critère principal : une ablation de fuite à jeu de test figé. Même jeu de test
des deux côtés, même architecture, même budget, même nombre d'essais
d'entraînement ; une seule variable manipulée — la présence des sujets de test
dans l'entraînement. L'écart C − B, souvent cité, additionne au contraire trois
choses (fuite d'identité, fuite d'adjacence, population de test différente) et
n'est rapporté ici que comme décomposition descriptive.
"""
import argparse, json, os, time
import numpy as np

import modeles as M

MOTEUR = ["FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6",
          "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
          "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6"]
NON_MOTEUR = ["Fp1", "Fpz", "Fp2", "AF7", "AF3", "AFz", "AF4", "AF8",
              "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",
              "O1", "Oz", "O2", "Iz"]


def charger(dossier, sujets):
    Xs, ys, se, su = [], [], [], []
    for s in sujets:
        d = np.load(os.path.join(dossier, f"{s}.npz"))
        Xs.append(d["X"]); ys.append(d["y"]); se.append(d["serie"])
        su.append(np.full(len(d["y"]), s))
    X = M.zscore_par_essai(np.concatenate(Xs))
    return X, np.concatenate(ys), np.concatenate(se), np.concatenate(su)


def fabrique(nom, n_can, n_ech, graine, epoques, n_classes=2):
    if nom == "eegnet":
        return M.EEGNet(n_can, n_ech, n_classes, epoques=epoques, graine=graine)
    if nom == "csp_lda":
        return M.CSPLDA(graine=graine)
    return M.TangentLogistique(graine=graine)


def exactitude(y, p):
    return float((y == p).mean())


def bootstrap_grappes(bon_L, bon_N, sujets, n=2000, graine=0):
    """Intervalle sur l'écart apparié, en rééchantillonnant les SUJETS de test."""
    rng = np.random.default_rng(graine)
    uniques = np.unique(sujets)
    idx = {s: np.where(sujets == s)[0] for s in uniques}
    tir = []
    for _ in range(n):
        ch = rng.choice(uniques, size=len(uniques), replace=True)
        sel = np.concatenate([idx[s] for s in ch])
        tir.append(bon_L[sel].mean() - bon_N[sel].mean())
    tir = np.array(tir)
    return [round(float(np.percentile(tir, 2.5)), 4), round(float(np.percentile(tir, 97.5)), 4)]


def mcnemar(bon_L, bon_N):
    b = int((bon_L & ~bon_N).sum())
    c = int((~bon_L & bon_N).sum())
    if b + c == 0:
        return {"b": b, "c": c, "p": 1.0}
    try:
        from scipy.stats import binomtest
        p = float(binomtest(b, b + c, 0.5).pvalue)
    except Exception:
        p = None
    return {"b": b, "c": c, "p": p}


# ------------------------------------------------------- critère principal
def ablation(X, y, se, su, noms, graines, epoques, n_partitions=5, graine=0):
    rng = np.random.default_rng(graine)
    sujets = np.unique(su)
    res = {n: {"par_partition": []} for n in noms}
    for part in range(n_partitions):
        test_su = rng.choice(sujets, size=max(2, int(round(0.2 * len(sujets)))), replace=False)
        est_test = np.isin(su, test_su)
        mT = est_test & (se == 12)                   # jeu de test figé
        mL = (est_test & (se != 12)) | (~est_test)   # avec fuite
        mN = ~est_test                               # sans fuite
        iL, iN, iT = np.where(mL)[0], np.where(mN)[0], np.where(mT)[0]
        # même taille d'entraînement des deux côtés, sinon on mesure la taille
        taille = min(len(iL), len(iN))
        iL = rng.choice(iL, taille, replace=False)
        iN = rng.choice(iN, taille, replace=False)
        for nom in noms:
            accs = {"L": [], "N": []}
            bons = {"L": [], "N": []}
            for g in graines:
                for cle, idx in (("L", iL), ("N", iN)):
                    mod = fabrique(nom, X.shape[1], X.shape[2], g, epoques)
                    p = mod.ajuster_predire(X[idx], y[idx], X[iT])
                    accs[cle].append(exactitude(y[iT], p))
                    bons[cle].append(y[iT] == p)
                if nom != "eegnet":
                    break                            # déterministe : une seule graine
            bL = np.stack(bons["L"]).mean(0) > 0.5
            bN = np.stack(bons["N"]).mean(0) > 0.5
            res[nom]["par_partition"].append({
                "sujets_test": [str(s) for s in sorted(test_su)],
                "essais_test": int(len(iT)),
                "essais_entrainement": int(taille),
                "acc_avec_fuite": round(float(np.mean(accs["L"])), 4),
                "acc_sans_fuite": round(float(np.mean(accs["N"])), 4),
                "delta_fuite": round(float(np.mean(accs["L"]) - np.mean(accs["N"])), 4),
                "ecart_type_graines_L": round(float(np.std(accs["L"])), 4),
                "ic95_bootstrap_sujets": bootstrap_grappes(bL, bN, su[iT], graine=part),
                "mcnemar": mcnemar(bL, bN),
            })
            print(f"  [{nom}] partition {part}: Δ = "
                  f"{res[nom]['par_partition'][-1]['delta_fuite']:+.4f}", flush=True)
    for nom in noms:
        d = [p["delta_fuite"] for p in res[nom]["par_partition"]]
        res[nom]["delta_fuite_moyen"] = round(float(np.mean(d)), 4)
        res[nom]["delta_fuite_ecart_type_partitions"] = round(float(np.std(d)), 4)
    return res


# ------------------------------------------------- décomposition descriptive
def descriptifs(X, y, se, su, noms, graines, epoques, graine=0):
    rng = np.random.default_rng(graine)
    sujets = np.unique(su)
    out = {}
    # A_pooled : séries 4 et 8 de tous à l'entraînement, série 12 de tous au test
    iA_tr, iA_te = np.where(se != 12)[0], np.where(se == 12)[0]
    # B : 5 plis sujet-wise
    ordre = rng.permutation(sujets)
    plis = np.array_split(ordre, 5)
    # C : mélange naïf au niveau essai
    perm = rng.permutation(len(y))
    coupe = int(0.8 * len(y))
    iC_tr, iC_te = perm[:coupe], perm[coupe:]
    for nom in noms:
        bloc = {}
        gr = graines if nom == "eegnet" else graines[:1]
        a = [exactitude(y[iA_te], fabrique(nom, X.shape[1], X.shape[2], g, epoques)
                        .ajuster_predire(X[iA_tr], y[iA_tr], X[iA_te])) for g in gr]
        bloc["A_sujets_connus"] = {"acc": round(float(np.mean(a)), 4),
                                   "ecart_type": round(float(np.std(a)), 4),
                                   "n_test": int(len(iA_te))}
        accs_b = []
        for g in gr:
            bons = np.zeros(len(y), bool); vus = np.zeros(len(y), bool)
            for pl in plis:
                te = np.where(np.isin(su, pl))[0]; tr = np.where(~np.isin(su, pl))[0]
                p = fabrique(nom, X.shape[1], X.shape[2], g, epoques).ajuster_predire(X[tr], y[tr], X[te])
                bons[te] = (y[te] == p); vus[te] = True
            accs_b.append(float(bons[vus].mean()))
        bloc["B_sujets_nouveaux"] = {"acc": round(float(np.mean(accs_b)), 4),
                                     "ecart_type": round(float(np.std(accs_b)), 4),
                                     "n_test": int(len(y))}
        c = [exactitude(y[iC_te], fabrique(nom, X.shape[1], X.shape[2], g, epoques)
                        .ajuster_predire(X[iC_tr], y[iC_tr], X[iC_te])) for g in gr]
        bloc["C_melange_naif"] = {"acc": round(float(np.mean(c)), 4),
                                  "ecart_type": round(float(np.std(c)), 4),
                                  "n_test": int(len(iC_te))}
        bloc["C_moins_A"] = round(bloc["C_melange_naif"]["acc"] - bloc["A_sujets_connus"]["acc"], 4)
        bloc["A_moins_B"] = round(bloc["A_sujets_connus"]["acc"] - bloc["B_sujets_nouveaux"]["acc"], 4)
        bloc["C_moins_B"] = round(bloc["C_melange_naif"]["acc"] - bloc["B_sujets_nouveaux"]["acc"], 4)
        bloc["note_C_moins_B"] = ("différence ponctuelle sans intervalle : l'incertitude de B "
                                  "porte sur des sujets nouveaux, celle de C sur un tirage "
                                  "d'essais chez des sujets connus ; les deux ne sont pas comparables")
        out[nom] = bloc
        print(f"  [{nom}] A {bloc['A_sujets_connus']['acc']:.3f} "
              f"B {bloc['B_sujets_nouveaux']['acc']:.3f} "
              f"C {bloc['C_melange_naif']['acc']:.3f}", flush=True)
    return out


# ------------------------------------------------------------- contrôles
def controle_identite(X, y, se, su, epoques, graines):
    """Déclaré d'avance : seule une exactitude élevée sera interprétée. Une
    exactitude basse serait indistinguable d'un échec d'optimisation et sera
    rapportée comme non concluante."""
    cls = {s: i for i, s in enumerate(np.unique(su))}
    cible = np.array([cls[s] for s in su])
    itr, ite = np.where(se != 12)[0], np.where(se == 12)[0]
    out = {"n_classes": len(cls), "niveau_de_chance": round(1 / len(cls), 4),
           "declaration": "seule une exactitude élevée est interprétée"}
    a = [exactitude(cible[ite], M.EEGNet(X.shape[1], X.shape[2], len(cls), epoques=epoques,
                                         graine=g).ajuster_predire(X[itr], cible[itr], X[ite]))
         for g in graines]
    out["eegnet"] = {"acc": round(float(np.mean(a)), 4), "ecart_type": round(float(np.std(a)), 4)}
    # référence non apprise en profondeur : log-variance par canal + logistique
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    V = np.log(X.var(axis=2) + 1e-12)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    p = clf.fit(V[itr], cible[itr]).predict(V[ite])
    out["log_variance_logistique"] = {"acc": round(exactitude(cible[ite], p), 4)}
    return out


def controle_permutation(X, y, se, su, epoques, graine=0):
    """Un entraînement complet sur étiquettes permutées doit retomber au niveau
    de chance. Il détecte toute fuite résiduelle dans la chaîne."""
    rng = np.random.default_rng(graine)
    yp = rng.permutation(y)
    sujets = np.unique(su)
    te_su = rng.choice(sujets, size=max(2, len(sujets) // 5), replace=False)
    te = np.where(np.isin(su, te_su))[0]; tr = np.where(~np.isin(su, te_su))[0]
    p = M.EEGNet(X.shape[1], X.shape[2], epoques=epoques, graine=graine).ajuster_predire(X[tr], yp[tr], X[te])
    return {"acc": round(exactitude(yp[te], p), 4), "niveau_de_chance": 0.5}


def controle_electrodes(X, y, se, su, canaux, noms, graines, epoques, graine=0):
    out = {}
    for etiquette, liste in (("moteur", MOTEUR), ("non_moteur", NON_MOTEUR)):
        idx = [canaux.index(c) for c in liste if c in canaux]
        out[etiquette] = {"n_canaux": len(idx),
                          "resultats": descriptifs(X[:, idx], y, se, su, noms, graines,
                                                   epoques, graine=graine)}
    return out


def main(a):
    st = json.load(open(os.path.join(a.essais, "stats_eeg.json"), encoding="utf-8"))
    analyses = st["sujets_analyses"]
    canaux = st.get("canaux", [])
    X, y, se, su = charger(a.essais, analyses)
    print(f"{len(analyses)} sujets analysés, {len(y)} essais, {X.shape}", flush=True)
    graines = tuple(range(a.graines))
    noms = ["eegnet", "csp_lda", "tangent"]
    t0 = time.time()
    rapport = {
        "critere_principal": ("delta_fuite = exactitude(modele entraine AVEC les series 4 et 8 "
                              "des sujets de test) moins exactitude(modele entraine sans elles), "
                              "sur le MEME jeu de test figé (serie 12 des sujets de test), "
                              "a nombre d'essais d'entrainement egal. Tout le reste est exploratoire."),
        "condition_echec_preenregistree": ("si delta_fuite < 3 points avec un intervalle incluant 0 "
                                           "pour les deux familles de modeles, l'hypothese est refutee "
                                           "et c'est le resultat"),
        "niveau_de_chance": 0.5,
        "sujets_analyses": len(analyses),
        "sujets_developpement_exclus": len(st["sujets_developpement"]),
        "essais": int(len(y)),
        "eegnet_parametres": M.EEGNet.n_parametres(X.shape[1], X.shape[2]),
        "epoques": a.epoques,
        "graines": a.graines,
        "note_fenetres": ("une seule fenetre par essai, aucun chevauchement : l'augmentation par "
                          "fenetres glissantes appliquee avant le decoupage est la fuite la plus "
                          "repandue sur cette base, elle est exclue par construction"),
    }
    print("ablation (critère principal)", flush=True)
    rapport["ablation"] = ablation(X, y, se, su, noms, graines, a.epoques,
                                   n_partitions=a.partitions)
    print("décomposition descriptive", flush=True)
    rapport["descriptifs"] = descriptifs(X, y, se, su, noms, graines, a.epoques)
    print("contrôles", flush=True)
    rapport["controle_identite"] = controle_identite(X, y, se, su, a.epoques, graines)
    rapport["controle_permutation"] = controle_permutation(X, y, se, su, a.epoques)
    if canaux:
        rapport["controle_electrodes"] = controle_electrodes(X, y, se, su, canaux,
                                                             ["eegnet", "tangent"], graines, a.epoques)
    rapport["duree_minutes"] = round((time.time() - t0) / 60, 1)
    os.makedirs(a.out, exist_ok=True)
    json.dump(rapport, open(os.path.join(a.out, "resultats.json"), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print("écrit :", os.path.join(a.out, "resultats.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--essais", default="essais")
    ap.add_argument("--out", default="results")
    ap.add_argument("--epoques", type=int, default=60)
    ap.add_argument("--graines", type=int, default=3)
    ap.add_argument("--partitions", type=int, default=5)
    main(ap.parse_args())
