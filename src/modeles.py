"""Les trois familles de modèles, identiques dans tous les protocoles.

Une référence linéaire est indispensable : en transfert inter-sujet, les méthodes
linéaires battent régulièrement les réseaux compacts, et si l'effet mesuré est du
même ordre pour les deux familles, la conclusion porte sur le protocole et non sur
le modèle.
"""
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def zscore_par_essai(X, par_canal=True):
    """Normalisation par essai : aucune statistique inter-essais, donc aucune
    fuite possible, quel que soit le découpage.

    par_canal=True  : chaque canal de chaque essai ramené à une variance de 1.
                      C'est l'usage standard avec EEGNet.
    par_canal=False : un seul facteur d'échelle par essai, les rapports
                      d'amplitude ENTRE canaux sont préservés.

    La distinction n'est pas cosmétique. L'imagerie motrice se lit dans une
    asymétrie de puissance entre C3 et C4 ; normaliser canal par canal met leur
    variance à 1 toutes les deux et n'en laisse que la structure de corrélation.
    CSP, l'espace tangent et toute caractéristique de puissance doivent donc
    recevoir la version à échelle préservée — sinon la référence linéaire est
    amputée par construction, et un « le réseau bat CSP » ne serait qu'un
    artefact de prétraitement."""
    m = X.mean(axis=2, keepdims=True)
    s = X.std(axis=2 if par_canal else (1, 2), keepdims=True)
    return ((X - m) / np.maximum(s, 1e-12)).astype(np.float32)


# ---------------------------------------------------------------- EEGNet
def _torch():
    import torch
    return torch


class EEGNet:
    """EEGNet-8,2 : environ 3 000 paramètres. Le budget d'époques est fixé a priori,
    jamais choisi sur une métrique de validation ni sur un jeu de test. Les 15 sujets
    gelés sont exclus de l'analyse mais n'ont servi à aucun réglage."""

    def __init__(self, n_canaux, n_ech, n_classes=2, epoques=60, lot=64, lr=1e-3,
                 graine=0, appareil=None):
        self.p = dict(n_canaux=n_canaux, n_ech=n_ech, n_classes=n_classes,
                      epoques=epoques, lot=lot, lr=lr, graine=graine)
        torch = _torch()
        self.appareil = appareil or ("cuda" if torch.cuda.is_available() else "cpu")

    def _reseau(self):
        torch = _torch()
        nn = torch.nn
        C, T, K = self.p["n_canaux"], self.p["n_ech"], self.p["n_classes"]
        F1, D, F2 = 8, 2, 16
        return nn.Sequential(
            nn.Conv2d(1, F1, (1, 64), padding="same", bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (C, 1), groups=F1, bias=False),   # spatial, en profondeur
            nn.BatchNorm2d(F1 * D), nn.ELU(),
            nn.AvgPool2d((1, 4)), nn.Dropout(0.25),
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding="same", groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, (1, 1), bias=False),              # séparable
            nn.BatchNorm2d(F2), nn.ELU(),
            nn.AvgPool2d((1, 8)), nn.Dropout(0.25),
            nn.Flatten(), nn.LazyLinear(K))

    def ajuster_predire(self, Xtr, ytr, Xte):
        torch = _torch()
        torch.manual_seed(self.p["graine"])
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        net = self._reseau().to(self.appareil)
        Xtr_t = torch.tensor(Xtr).unsqueeze(1)
        ytr_t = torch.tensor(ytr)
        with torch.no_grad():                      # initialise LazyLinear
            net(Xtr_t[:2].to(self.appareil))
        opt = torch.optim.AdamW(net.parameters(), lr=self.p["lr"], weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.p["epoques"])
        perte = torch.nn.CrossEntropyLoss()
        n = len(ytr)
        rng = np.random.default_rng(self.p["graine"])
        net.train()
        for _ in range(self.p["epoques"]):
            ordre = rng.permutation(n)
            for i in range(0, n, self.p["lot"]):
                idx = ordre[i:i + self.p["lot"]]
                if len(idx) < 2:
                    continue
                xb = Xtr_t[idx].to(self.appareil)
                yb = ytr_t[idx].to(self.appareil)
                opt.zero_grad()
                l = perte(net(xb), yb)
                l.backward()
                opt.step()
                self._contraindre(net)
            sch.step()
        net.eval()
        sorties = []
        with torch.no_grad():
            Xte_t = torch.tensor(Xte).unsqueeze(1)
            for i in range(0, len(Xte), 256):
                sorties.append(net(Xte_t[i:i + 256].to(self.appareil)).cpu().numpy())
        return np.concatenate(sorties).argmax(1)

    @staticmethod
    def _contraindre(net):
        """Contraintes de norme de l'article EEGNet : noyau spatial en profondeur
        à max_norm 1, couche dense à max_norm 0,25. Sans elles, la régularisation
        du modèle n'est plus celle qui est citée."""
        torch = _torch()
        with torch.no_grad():
            w = net[2].weight
            n = w.norm(2, dim=(1, 2, 3), keepdim=True).clamp(min=1e-12)
            w.mul_(n.clamp(max=1.0) / n)
            d = net[-1].weight
            nd = d.norm(2, dim=1, keepdim=True).clamp(min=1e-12)
            d.mul_(nd.clamp(max=0.25) / nd)

    @staticmethod
    def n_parametres(n_canaux, n_ech, n_classes=2):
        torch = _torch()
        m = EEGNet(n_canaux, n_ech, n_classes)
        net = m._reseau()
        with torch.no_grad():
            net(torch.zeros(2, 1, n_canaux, n_ech))
        return sum(p.numel() for p in net.parameters())


# ------------------------------------------------- références linéaires
class CSPLDA:
    """CSP (6 composantes) + analyse discriminante linéaire : la référence
    historique de l'imagerie motrice."""

    def __init__(self, n_composantes=6):
        self.n = n_composantes

    def ajuster_predire(self, Xtr, ytr, Xte):
        from mne.decoding import CSP
        csp = CSP(n_components=self.n, reg="ledoit_wolf", log=True, norm_trace=False)
        Ztr = csp.fit_transform(Xtr.astype(np.float64), ytr)
        Zte = csp.transform(Xte.astype(np.float64))
        return LinearDiscriminantAnalysis().fit(Ztr, ytr).predict(Zte)


def _covariances(X):
    """Covariances régularisées par essai, normalisées en trace."""
    n, c, t = X.shape
    Xc = X - X.mean(2, keepdims=True)
    C = np.einsum("nct,ndt->ncd", Xc, Xc) / (t - 1)
    tr = np.trace(C, axis1=1, axis2=2)[:, None, None]
    C = C / np.maximum(tr / c, 1e-12)
    C += 1e-3 * np.eye(c)[None]
    return C


def _logm_spd(C):
    w, V = np.linalg.eigh(C)
    w = np.maximum(w, 1e-10)
    return (V * np.log(w)[..., None, :]) @ np.swapaxes(V, -1, -2)


def _puissance_spd(C, p):
    w, V = np.linalg.eigh(C)
    w = np.maximum(w, 1e-10)
    return (V * (w ** p)[..., None, :]) @ np.swapaxes(V, -1, -2)


class TangentLogistique:
    """Covariances, projection dans l'espace tangent au point de référence des
    données d'entraînement, puis régression logistique. C'est l'approche
    riemannienne, écrite ici sans dépendance supplémentaire. Déterministe :
    aucune graine."""

    def ajuster_predire(self, Xtr, ytr, Xte):
        Ctr, Cte = _covariances(Xtr), _covariances(Xte)
        # point de référence : moyenne log-euclidienne de l'ENTRAÎNEMENT seul
        Lm = _logm_spd(Ctr).mean(0)
        w, V = np.linalg.eigh(Lm)
        Ref = (V * np.exp(w)[None, :]) @ V.T
        Rm = _puissance_spd(Ref, -0.5)

        def tangente(C):
            S = _logm_spd(Rm @ C @ Rm)
            iu = np.triu_indices(S.shape[-1])
            poids = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
            return S[:, iu[0], iu[1]] * poids

        Ztr, Zte = tangente(Ctr), tangente(Cte)
        # sans mise à l'échelle, la pénalité L2 traite inégalement la diagonale,
        # les termes hors diagonale et leur facteur racine de deux
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
        return clf.fit(Ztr, ytr).predict(Zte)
