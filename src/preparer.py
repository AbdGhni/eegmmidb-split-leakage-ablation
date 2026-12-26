"""Prépare les essais d'imagerie motrice de eegmmidb (PhysioNet).

Séries 4, 8 et 12 uniquement : imaginer de serrer le poing gauche (T1) ou le
poing droit (T2). Les séries 6, 10 et 14 portent les mêmes étiquettes T1/T2 mais
désignent « les deux poings » et « les deux pieds » : les confondre reviendrait à
mélanger quatre classes sous deux étiquettes. Le code refuse toute autre série.

Prétraitement sur le signal continu, avant découpage, dans cet ordre : filtre à
phase nulle, repérage des mauvais canaux sur données NON référencées, interpolation,
puis moyenne commune. L'ordre inverse laisserait la moyenne commune répandre le bruit
d'un canal fautif sur les 63 autres avant qu'on le cherche, et laverait ce canal vers
la moyenne, le rendant moins détectable. Une seule fenêtre par essai, aucun
chevauchement — l'augmentation par fenêtres glissantes appliquée avant le
découpage est la fuite la plus répandue sur cette base, et elle est exclue ici
par construction.
"""
import argparse, json, os, urllib.request
import numpy as np

BASE = "https://physionet.org/files/eegmmidb/1.0.0"
SERIES = (4, 8, 12)
SFREQ = 160.0
BANDE = (8.0, 30.0)
T_DEB, T_FIN = 0.5, 3.5          # secondes après le top
N_ECH = int(round((T_FIN - T_DEB) * SFREQ))   # 480
# Le rejet d'essai est RELATIF au sujet. Un seuil absolu en microvolts écarterait
# les sujets enregistrés avec un gain élevé plutôt que les essais bruités : sur
# cette base, la crête-à-crête médiane d'un essai va de 27 µV (S020) à 253 µV
# (S099), soit un facteur dix entre sujets. Un seuil fixe à 150 µV écartait 60 %
# des sujets, et les écartait sur leur amplitude d'enregistrement — c'est-à-dire
# sur la dimension même qu'une étude inter-sujet examine. Le critère ci-dessous
# ne regarde aucune étiquette et ne compare jamais deux sujets entre eux.
K_IQR = 4.0                      # essai rejeté au-delà de mediane + K_IQR x IQR du sujet
PTP_ABSURDE = 1e-3               # garde-fou absolu : 1000 µV, saturation franche
PLAT = 1e-7
# Un canal durablement bruité suffirait sinon à faire rejeter tous les essais d'un
# sujet : il est repéré sur la médiane de ses essais, puis interpolé à partir de
# ses voisins. Le repérage ne regarde aucune étiquette, et il est RELATIF aux
# autres canaux de la même série, pour la même raison que le rejet d'essai : un
# seuil absolu désignerait « mauvais » tous les canaux d'un sujet enregistré avec
# un gain élevé, et ferait disparaître la série entière.
K_IQR_CANAL = 4.0
MAX_CANAUX_INTERPOLES = 16


def nom_standard(n):
    """« Fc5. » → « FC5 », « Cz.. » → « Cz » : les EDF de cette base n'utilisent pas
    la nomenclature 10-05, ce qui empêche sinon de poser un montage."""
    n = n.strip(".").upper()
    if n.endswith("Z"):
        n = n[:-1] + "z"
    if n.startswith("FP"):
        n = "Fp" + n[2:]
    return n
# exclusions déclarées d'avance : S089 est à 128 Hz, les trois autres ont des
# annotations ou des durées de séries non conformes
EXCLUS = {88, 89, 92, 100}
N_DEV = 15                       # sujets de développement, gelés hors analyse


def telecharger(sujet, serie, dest):
    nom = f"S{sujet:03d}R{serie:02d}.edf"
    d = os.path.join(dest, f"S{sujet:03d}")
    os.makedirs(d, exist_ok=True)
    cible = os.path.join(d, nom)
    if os.path.exists(cible) and os.path.getsize(cible) > 0:
        return cible
    url = f"{BASE}/S{sujet:03d}/{nom}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=180) as r, open(cible, "wb") as f:
        f.write(r.read())
    return cible


CANAUX = []        # rempli à la première lecture, pour être publié avec les essais


def lire_serie(chemin, serie):
    import mne
    mne.set_log_level("ERROR")
    assert serie in SERIES, f"série {serie} interdite : seules {SERIES} sont des séries d'imagination gauche/droite"
    raw = mne.io.read_raw_edf(chemin, preload=True, verbose=False)
    if abs(raw.info["sfreq"] - SFREQ) > 1e-6:
        return None, f"frequence {raw.info['sfreq']}"
    if len(raw.ch_names) != 64:
        return None, f"{len(raw.ch_names)} canaux"
    raw.rename_channels({c: nom_standard(c) for c in raw.ch_names})
    if not CANAUX:
        CANAUX.extend(raw.ch_names)
    raw.set_montage("standard_1005", on_missing="raise", verbose=False)
    # Ordre : filtrer, repérer les mauvais canaux sur des données NON référencées,
    # interpoler, et seulement ensuite la moyenne commune. L'ordre inverse est un
    # piège : la moyenne commune soustrait à chaque canal la moyenne des 64, donc
    # un canal bruité injecte son bruit dans les 63 autres avant qu'on le cherche,
    # et se trouve lui-même partiellement lavé vers la moyenne, ce qui le rend
    # moins détectable. mne exclut du calcul de la moyenne les canaux marqués
    # mauvais : c'est exactement le mécanisme prévu pour faire les choses dans
    # cet ordre. Interpoler APRÈS le référencement casserait de plus la contrainte
    # de somme nulle, et « moyenne commune » deviendrait inexact.
    raw.filter(BANDE[0], BANDE[1], method="fir", phase="zero",
               fir_design="firwin", verbose=False)
    ev, eid = mne.events_from_annotations(raw, verbose=False)
    if "T1" not in eid or "T2" not in eid:
        return None, "annotations T1/T2 absentes"

    def decouper(data):
        essais, etiquettes = [], []
        for ech, _, code in ev:
            if code == eid["T1"]:
                y = 0                  # poing gauche imaginé
            elif code == eid["T2"]:
                y = 1                  # poing droit imaginé
            else:
                continue
            d0 = ech + int(round(T_DEB * SFREQ))
            if d0 + N_ECH > data.shape[1]:
                continue               # essai tronqué en fin de série
            essais.append(data[:, d0:d0 + N_ECH])
            etiquettes.append(y)
        return essais, etiquettes

    essais, etiquettes = decouper(raw.get_data())
    if not essais:
        return None, "aucun essai exploitable"

    # repérage relatif aux autres canaux de la même série, aveugle aux étiquettes
    X = np.stack(essais)
    med = np.median(X.max(2) - X.min(2), axis=0)
    q1, mm, q3 = np.percentile(med, [25, 50, 75])
    seuil_canal = mm + K_IQR_CANAL * max(q3 - q1, 1e-9)
    mauvais = [c for c, m in zip(raw.ch_names, med) if m > seuil_canal or m < PLAT]
    if len(mauvais) >= MAX_CANAUX_INTERPOLES:
        return None, f"{len(mauvais)} canaux mauvais"
    if mauvais:
        raw.info["bads"] = mauvais
        raw.interpolate_bads(reset_bads=True, verbose=False)
    raw.set_eeg_reference("average", projection=False, verbose=False)
    essais, etiquettes = decouper(raw.get_data())
    X = np.stack(essais)
    return (X.astype(np.float32), np.array(etiquettes, np.int64), len(mauvais)), None


def rejet(X):
    """Rejet d'essais, aveugle aux étiquettes et propre à un sujet : on écarte les
    essais dont l'amplitude sort de la distribution du sujet lui-même, plus un
    garde-fou absolu contre la saturation et les canaux plats.
    Renvoie le masque des essais à écarter et le seuil retenu, pour le journal."""
    ptp = X.max(2) - X.min(2)
    pire = ptp.max(1)
    q1, med, q3 = np.percentile(pire, [25, 50, 75])
    seuil = med + K_IQR * max(q3 - q1, 1e-9)
    return (pire > seuil) | (pire > PTP_ABSURDE) | (ptp < PLAT).any(1), float(seuil)


def main(a):
    os.makedirs(a.out, exist_ok=True)
    journal, stats = [], {}
    sujets = [s for s in range(1, 110) if s not in EXCLUS]
    for s in sujets:
        Xs, ys, rs = [], [], []
        lignes = []
        for serie in SERIES:
            try:
                ch = telecharger(s, serie, a.data)
                res, err = lire_serie(ch, serie)
            except Exception as e:
                res, err = None, repr(e)[:80]
            if res is None:
                lignes.append({"sujet": s, "serie": serie, "essais": 0,
                               "canaux_interpoles": 0, "motif": err})
                continue
            X, y, n_interp = res
            lignes.append({"sujet": s, "serie": serie, "essais": int(len(y)),
                           "canaux_interpoles": int(n_interp), "motif": None})
            Xs.append(X); ys.append(y)
            rs.append(np.full(len(y), serie, np.int64))
        journal += lignes
        if not Xs:
            continue
        X = np.concatenate(Xs); y = np.concatenate(ys); r = np.concatenate(rs)
        tot = len(y)
        mauvais, seuil = rejet(X)
        X, y, r = X[~mauvais], y[~mauvais], r[~mauvais]
        rej = int(mauvais.sum())
        part = rej / tot if tot else 1.0
        stats[f"S{s:03d}"] = {"essais_bruts": tot, "rejetes": rej,
                              "canaux_interpoles": sum(l["canaux_interpoles"] for l in lignes),
                              "part_rejetee": round(part, 3), "retenus": int(len(y)),
                              "seuil_ptp_uV": round(seuil * 1e6, 1),
                              "gauche": int((y == 0).sum()), "droite": int((y == 1).sum()),
                              "ecarte_trop_de_rejets": bool(part > 0.20)}
        if part > 0.20:
            continue                   # sujet écarté, critère déclaré d'avance
        np.savez_compressed(os.path.join(a.out, f"S{s:03d}.npz"), X=X, y=y, serie=r)
        print(f"S{s:03d} : {len(y)} essais retenus ({rej} rejetés)", flush=True)

    gardes = sorted(k for k, v in stats.items() if not v["ecarte_trop_de_rejets"])
    rng = np.random.default_rng(a.seed)
    dev = sorted(rng.choice(gardes, size=min(N_DEV, len(gardes)), replace=False).tolist())
    resume = {
        "source": "eegmmidb v1.0.0 (PhysioNet), séries 4, 8, 12",
        "exclusions_declarees": sorted(EXCLUS),
        "sujets_lus": len(stats),
        "sujets_ecartes_trop_de_rejets": [k for k, v in stats.items() if v["ecarte_trop_de_rejets"]],
        "sujets_gardes": len(gardes),
        "sujets_developpement": dev,
        "sujets_analyses": [k for k in gardes if k not in dev],
        "essais_retenus_total": sum(v["retenus"] for k, v in stats.items() if k in gardes),
        "essais_median_par_sujet": float(np.median([stats[k]["retenus"] for k in gardes])),
        "pretraitement": {"ordre": ("filtre, reperage des mauvais canaux sur donnees NON "
                                    "referencees, interpolation, puis moyenne commune"),
                          "reference": "moyenne commune", "bande_hz": list(BANDE),
                          "fenetre_s": [T_DEB, T_FIN], "echantillons": N_ECH,
                          "canaux": 64, "fenetres_par_essai": 1,
                          "canaux_mauvais": f"canal dont la ptp mediane depasse mediane + {K_IQR_CANAL} x IQR des canaux de la meme serie : interpole depuis ses voisins ; serie ecartee au-dela de {MAX_CANAUX_INTERPOLES} canaux",
                          "rejet": f"essai ecarte si sa crete-a-crete depasse mediane + {K_IQR} x IQR du sujet, ou {PTP_ABSURDE*1e6:.0f} uV, ou si un canal est plat ; aveugle aux etiquettes",
                          "sujet_ecarte_si": "plus de 20 % d'essais rejetes"},
        "canaux": list(CANAUX),
        "par_sujet": stats,
    }
    json.dump(resume, open(os.path.join(a.out, "stats_eeg.json"), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    json.dump(journal, open(os.path.join(a.out, "journal_series.json"), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in resume.items() if k != "par_sujet"},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="brut")
    ap.add_argument("--out", default="essais")
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args())
