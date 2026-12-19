import numpy as np

c = 343.0


def transfer_matrix(points, sources, f, reflection=1.0):
    """G[m, l] : pression en points[m] pour la caisse l (monopole unitaire),
    plus l'image par rapport au sol z = 0 pondérée par `reflection`.

    points  : (M, 3) points de controle
    sources : (L, 3) centres acoustiques
    """
    k = 2*np.pi*f/c
    points = np.asarray(points, float)[:, None, :]
    sources = np.asarray(sources, float)[None, :, :]
    image = sources*np.array([1.0, 1.0, -1.0])

    r_direct = np.maximum(np.linalg.norm(points - sources, axis=2), 0.05)
    r_image = np.maximum(np.linalg.norm(points - image, axis=2), 0.05)
    return (np.exp(-1j*k*r_direct)/r_direct
            + reflection*np.exp(-1j*k*r_image)/r_image)


# Effort maximal autorise [dB] (eq. 16), a chaque frequence. Provisoire :
# a ajuster selon ce que le materiel (amplis, excursion) accepte.
effort_max = 8.0


def solve(G_B, p_target, effort_max=effort_max):
    """PM regularise sans DarkZone, sous contrainte d'effort :
    q minimise |p_T - G_B q|^2 avec effort(G_B, q) <= effort_max.

    La solution est celle de Tikhonov, q(beta) = (G_B^H G_B + beta I)^-1 G_B^H p_T,
    ou beta est le multiplicateur de la contrainte :
      - beta = 0 si le PM non regularise respecte deja effort_max ;
      - sinon beta est ajuste par dichotomie (sur log beta) pour que
        l'effort vaille effort_max.
    Si meme une regularisation tres forte ne descend pas sous effort_max, on
    renvoie la solution la plus regularisee. effort_max = None : PM non
    regularise.
    """
    A = G_B.conj().T @ G_B
    s, V = np.linalg.eigh(A)                    # A = V diag(s) V^H
    c = V.conj().T @ (G_B.conj().T @ p_target)
    s_mean = max(s.mean(), 1e-300)

    def q_of(beta):
        return V @ (c/np.maximum(s + beta, 1e-15*s_mean))

    q = q_of(0.0)
    if effort_max is None or effort(G_B, q) <= effort_max:
        return q

    # Encadrement : lo viole la contrainte, hi la respecte
    lo, hi = 1e-12*s_mean, s_mean
    while effort(G_B, q_of(hi)) > effort_max:
        lo, hi = hi, 10*hi
        if hi > 1e12*s_mean:
            return q_of(hi)
    for _ in range(50):
        mid = np.sqrt(lo*hi)
        if effort(G_B, q_of(mid)) > effort_max:
            lo = mid
        else:
            hi = mid
        if hi/lo < 1.001:
            break
    return q_of(hi)


def uniform_level_target(G_B, effort_max=effort_max, n_iter=30):
    """Cible de module constant, de phase libre.

    On alterne : cible de module fixe avec la phase du champ courant, puis
    resolution du pressure matching sous contrainte d'effort. Le point de
    depart est q = 1.

    Le module de la cible est fixe au module moyen des caisses en phase. S'il
    suivait le module moyen du champ courant, le niveau baisserait a chaque
    iteration (l'ajustement aux moindres carres perd de l'energie) jusqu'a
    sortir de la precision numerique. Le resultat ne change pas a un facteur
    pres : la contrainte d'effort ne depend pas de l'echelle.
    """
    q = np.ones(G_B.shape[1], dtype=complex)
    amplitude = np.mean(np.abs(G_B @ q))
    for _ in range(n_iter):
        p = G_B @ q
        p_target = amplitude*np.exp(1j*np.angle(p))
        q = solve(G_B, p_target, effort_max)
    return q


# --- Indicateurs ------------------------------------------------------------

def level_spread(G_B, q):
    """Ecart L_max - L_min [dB] du SPL sur la bright zone."""
    spl = 20*np.log10(np.abs(G_B @ q))
    return spl.max() - spl.min()


def level_std(G_B, q):
    """Ecart-type du SPL [dB] sur la bright zone."""
    return np.std(20*np.log10(np.abs(G_B @ q)))


def reproduction_error(G_B, q, p_target):
    """E_rr normalisee (eq. 17)."""
    e = p_target - G_B @ q
    return np.real(e.conj() @ e)/np.real(p_target.conj() @ p_target)


def effort(G_B, q):
    """Effort [dB] (eq. 16) : energie de q rapportee a celle des poids reels
    identiques (caisses en phase) qui donneraient la meme energie moyenne sur
    la bright zone. Meme definition que metrics.effort."""
    q_ref2 = np.mean(np.abs(G_B @ q)**2)/np.mean(np.abs(G_B @ np.ones(len(q)))**2)
    return 10*np.log10(np.real(q.conj() @ q)/(len(q)*q_ref2))