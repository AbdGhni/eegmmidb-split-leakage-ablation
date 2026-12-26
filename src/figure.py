"""Deux panneaux : les trois lectures des mêmes essais, et l'ablation de fuite
avec son intervalle, mise en regard de ce qui était disponible à exploiter."""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NOMS = {"eegnet": "EEGNet", "csp_lda": "CSP + LDA", "tangent": "Espace tangent"}
GRIS, ROUGE, BLEU = "#5b6670", "#c4452f", "#2f6fa8"


def main(a):
    r = json.load(open(os.path.join(a.results, "resultats.json"), encoding="utf-8"))
    mods = [m for m in ("eegnet", "csp_lda", "tangent") if m in r["descriptifs"]]
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))

    # 1. les trois lectures des mêmes essais
    d = r["descriptifs"]
    cles = [("C_melange_naif", "mélange naïf\n(essais tirés au hasard)", GRIS),
            ("A_poole_sujets_connus", "sujets connus\n(séries 4 et 8 → série 12)", ROUGE),
            ("B_sujets_nouveaux", "sujets nouveaux\n(découpage par sujet)", BLEU)]
    x = np.arange(len(mods))
    for i, (k, lab, col) in enumerate(cles):
        v = [d[m][k]["acc"] for m in mods]
        # barres d'erreur seulement là où il y a une dispersion à montrer : CSP et
        # l'espace tangent sont déterministes, un trait de longueur nulle suggérerait
        # une incertitude nulle là où il n'y a aucune estimation d'incertitude
        e = [d[m][k]["ecart_type"] or np.nan for m in mods]
        b = ax[0].bar(x + (i - 1) * 0.27, v, 0.26, yerr=e, capsize=3, color=col, label=lab)
        for rect, val in zip(b, v):
            ax[0].text(rect.get_x() + rect.get_width() / 2, val + 0.012, f"{val:.3f}",
                       ha="center", fontsize=7.5)
    ax[0].axhline(0.5, color="#999", lw=.9, ls=":")
    ax[0].text(len(mods) - 0.45, 0.508, "hasard", fontsize=7, color="#777")
    ax[0].set_xticks(x); ax[0].set_xticklabels([NOMS[m] for m in mods], fontsize=9)
    ax[0].set_ylabel("exactitude")
    ax[0].set_ylim(0.45, 0.76)
    ax[0].set_title("Trois découpages, trois jeux de test différents\n"
                    "(barres : dispersion entre graines, absente pour les modèles déterministes)",
                    fontsize=9)
    ax[0].legend(fontsize=7, loc="upper right", ncol=1)
    ax[0].grid(axis="y", alpha=.3)

    # 2. l'ablation : écart apparié et son intervalle
    delta = [r["ablation"][m]["global"]["delta_fuite"] * 100 for m in mods]
    ic = np.array([r["ablation"][m]["global"]["ic95_bootstrap_sujets"] for m in mods]) * 100
    err = np.vstack([np.array(delta) - ic[:, 0], ic[:, 1] - np.array(delta)])
    cols = [ROUGE if lo > 0 else GRIS for lo in ic[:, 0]]
    ax[1].axhline(0, color="#555", lw=1)
    ax[1].errorbar(x, delta, yerr=err, fmt="o", ms=8, capsize=5, lw=1.4,
                   ecolor="#888", mfc="none", mec="none")
    ax[1].scatter(x, delta, s=70, color=cols, zorder=3)
    for xi, v, lo in zip(x, delta, ic[:, 0]):
        ax[1].text(xi + 0.12, v, f"{v:+.1f}", fontsize=9, va="center",
                   color=ROUGE if lo > 0 else GRIS)
    ident = r["controle_identite"]["log_variance_logistique"]["acc"] * 100
    ax[1].set_xticks(x); ax[1].set_xticklabels([NOMS[m] for m in mods], fontsize=9)
    ax[1].set_ylabel("points d'exactitude gagnés\nen mettant les sujets de test\ndans l'entraînement")
    ax[1].set_xlim(-0.6, len(mods) - 0.25)
    ax[1].set_title("Ablation à jeu de test figé : ce que rapporte la présence\n"
                    f"des sujets de test (identité décodable à {ident:.1f} % sur ces fenêtres)",
                    fontsize=9)
    ax[1].grid(axis="y", alpha=.3)

    fig.tight_layout()
    p = os.path.join(a.results, "figure.png")
    fig.savefig(p, dpi=140)
    print("figure écrite :", p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    main(ap.parse_args())
