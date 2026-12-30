"""Redondeo controlado: de W (fraccional) a una tabla entera Y.

Se busca Y entera cercana a W que respete, con desviación acotada, las mismas familias de restricciones del ajuste:
perfiles (filas), unidades (columnas) y cada bloque en cada unidad. Es el problema de *apportionment*
multidimensional de Cembrano, Correa y Verdugo (2022): cada celda libre (parte fraccional > 0) es una hiperarista
que toca un vértice de cada familia, y el Algoritmo 1 (redondeo iterativo, Beck y Fiala 1981) garantiza
|sum_{e en v} (y_e - x_e)| <= u_l para todo vértice v de la familia l, siempre que sum_l 1 / (u_l + 2) <= 1.

Configuración usada (perfiles exactos): u = 0 para los perfiles y u = 2d - 4 para las d - 1 familias restantes
(unidades y bloques), con d = 2 + número de bloques. Así cada perfil conserva exactamente su número de personas y el
resto de los conteos se desvía a lo más 2d - 4 (en la práctica, mucho menos).

Método directo:
  1. Ajuste de filas y columnas (W con filas mu_p y columnas n exactas).
  2. x0 = parte fraccional de W en las celdas libres; se toma un vértice del politopo
     {0 <= x <= 1, A x = A x0} (cercano a W). Es factible por construcción porque x0 lo cumple.
  3. Algoritmo 1 desde ese vértice: en cada vuelta se fijan las aristas que quedan enteras.
Los LP se resuelven con HiGHS (incluido en scipy) o, si está disponible, con Gurobi.
"""
import time

import numpy as np
import scipy.sparse as sp

EPS = 1e-6       # W a menos de EPS de un entero se toma como entero
TOL = 1e-4       # tolerancia para considerar una arista entera en el redondeo iterativo


def enteros_vector(x, total):
    # x >= 0 a enteros que suman total (restos mayores)
    x = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
    x = x * total / x.sum()
    e = np.floor(x).astype(np.int64)
    e[np.argsort(-(x - e))[:int(total - e.sum())]] += 1
    return e


def ajustar_margenes(W, mu, n, tol=1e-11, max_iter=5000):
    # IPF solo en filas y columnas, en doble precisión
    W = np.asarray(W, dtype=np.float64).copy()
    for it in range(1, max_iter + 1):
        f = W.sum(axis=1)
        W *= np.divide(mu, f, out=np.zeros_like(f), where=f > 0)[:, None]
        g = W.sum(axis=0)
        W *= np.divide(n, g, out=np.zeros_like(g), where=g > 0)[None, :]
        if np.abs(W.sum(axis=1) - mu).max() < tol:
            break
    return W, it


# ---------------------------------------------------------------------------------------------------------------------
# Sistema lineal: una fila por vértice (perfil, unidad, (bloque, categoría, unidad)), una columna por celda libre
# ---------------------------------------------------------------------------------------------------------------------

def sistema(Wa, perfiles, n_cat):
    # n_cat: número de categorías de cada bloque, incluido el resto. Devuelve un dict con la matriz A (filas sin
    # celdas libres eliminadas), lado derecho A x0, costo (cercanía a W), familia de cada fila y la base entera F
    Wa = np.where(np.abs(Wa - np.round(Wa)) < EPS, np.round(Wa), Wa)
    F = np.floor(Wa)
    frac = Wa - F
    pi, mi = np.nonzero(frac > EPS)
    P, M = Wa.shape
    n_z = len(pi)
    filas = [pi, P + mi]
    familia = [np.zeros(P, np.int64), np.ones(M, np.int64)]
    off = P + M
    for j, C in enumerate(n_cat):
        filas.append(off + perfiles[pi, j] * M + mi)
        familia.append(np.full(C * M, 2 + j, np.int64))
        off += C * M
    familia = np.concatenate(familia)
    filas = np.concatenate(filas)
    cols = np.tile(np.arange(n_z), 2 + len(n_cat))
    usadas, filas = np.unique(filas, return_inverse=True)
    A = sp.csr_matrix((np.ones(len(cols)), (filas, cols)), shape=(len(usadas), n_z))
    x0 = frac[pi, mi]
    return {"A": A, "rhs": A @ x0, "costo": 1.0 - 2.0 * x0, "familia": familia[usadas], "pi": pi, "mi": mi,
            "F": F.astype(np.int64), "x0": x0, "n_familias": 2 + len(n_cat)}


# ---------------------------------------------------------------------------------------------------------------------
# Motores de LP: min c x, A x = b, 0 <= x <= 1, solución básica (vértice)
# ---------------------------------------------------------------------------------------------------------------------

_ENV_GUROBI = None


def _lp(A, b, c, motor="highs", hilos=0, tiempo=None):
    if motor == "highs":
        from scipy.optimize import linprog
        opciones = {"presolve": True}
        if tiempo:
            opciones["time_limit"] = float(tiempo)
        r = linprog(c, A_eq=A.tocsc(), b_eq=b, bounds=(0, 1), method="highs", options=opciones)
        if r.status != 0:
            raise RuntimeError(f"HiGHS no resolvió el LP: {r.message}")
        return np.clip(r.x, 0.0, 1.0)
    if motor == "gurobi":
        global _ENV_GUROBI
        try:
            import gurobipy as gp
            from gurobipy import GRB
        except ImportError as e:
            raise ImportError("motor_lp='gurobi' requiere gurobipy y una licencia") from e
        if _ENV_GUROBI is None:
            _ENV_GUROBI = gp.Env(empty=True)
            _ENV_GUROBI.setParam("OutputFlag", 0)
            _ENV_GUROBI.start()
        m = gp.Model(env=_ENV_GUROBI)
        x = m.addMVar(A.shape[1], lb=0.0, ub=1.0)
        m.addMConstr(A.tocsr(), x, "=", b)
        m.setObjective(np.asarray(c, dtype=np.float64) @ x, GRB.MINIMIZE)
        m.Params.Threads = int(hilos)
        m.Params.Crossover = -1
        if tiempo:
            m.Params.TimeLimit = float(tiempo)
        for intento in range(10):     # cortes transitorios de la licencia por red (error 28)
            try:
                m.optimize()
                break
            except gp.GurobiError as e:
                if e.errno != 28 or intento == 9:
                    raise
                time.sleep(30)
        if m.Status != GRB.OPTIMAL:
            raise RuntimeError(f"Gurobi no resolvió el LP (estado {m.Status})")
        xv = np.clip(np.asarray(x.X, dtype=np.float64), 0.0, 1.0)
        m.dispose()
        return xv
    raise ValueError(f"motor de LP desconocido: {motor!r} (usar 'highs' o 'gurobi')")


# ---------------------------------------------------------------------------------------------------------------------
# Algoritmo 1 (redondeo iterativo)
# ---------------------------------------------------------------------------------------------------------------------

def redondeo_iterativo(sis, x, u, motor="highs", hilos=0, tol=TOL, reportar=None):
    # u: cota por familia (array de largo n_familias). Devuelve (z entero en {0,1}, historial)
    A = sis["A"].tocsc()
    umbral = (np.asarray(u) + 2)[sis["familia"]]
    y = np.asarray(x, dtype=np.float64).copy()
    y[y < tol], y[y > 1 - tol] = 0.0, 1.0
    historial = []
    while True:
        frac = np.flatnonzero((y > tol) & (y < 1 - tol))
        if len(frac) == 0:
            break
        A_E = A[:, frac].tocsr()
        Q = np.flatnonzero(np.diff(A_E.indptr) >= umbral)
        if len(Q) == 0:
            historial.append({"fraccionales": len(frac), "Q": 0})
            break
        A_QE = A_E[Q]
        t0 = time.time()
        nuevo = _lp(A_QE, A_QE @ y[frac], sis["costo"][frac], motor, hilos)
        nuevo[nuevo < tol], nuevo[nuevo > 1 - tol] = 0.0, 1.0
        y[frac] = nuevo
        fijadas = int(((nuevo == 0) | (nuevo == 1)).sum())
        historial.append({"fraccionales": len(frac), "Q": len(Q), "fijadas": fijadas, "segundos": time.time() - t0})
        if reportar:
            reportar(f"redondeo: {len(frac):,} aristas fraccionales, |Q| = {len(Q):,}, fijadas {fijadas:,}")
        if fijadas == 0:
            break
    return np.round(y).astype(np.int64), historial


def reparar_filas(Y, Wa, mu):
    # La tolerancia del redondeo iterativo puede dejar un perfil con una persona de más o de menos (muchos valores
    # muy chicos en el vértice). Si faltan k, se suman en las k celdas con mayor Wa - Y; si sobran, se restan en las
    # celdas con Y > 0 y menor Wa - Y. Devuelve (Y, filas reparadas)
    Y = Y.copy()
    dif = np.round(mu).astype(np.int64) - Y.sum(axis=1)
    filas = np.flatnonzero(dif)
    for p in filas:
        k, r = int(dif[p]), Wa[p] - Y[p]
        if k > 0:
            Y[p, np.argsort(-r)[:k]] += 1
        else:
            cand = np.flatnonzero(Y[p] > 0)
            Y[p, cand[np.argsort(r[cand])[:-k]]] -= 1
    return Y, int(len(filas))


def _indicadora(cod, C):
    return sp.csr_matrix((np.ones(len(cod)), (cod, np.arange(len(cod)))), shape=(C, len(cod)))


def _redondear_parte(Wa, mu, perfiles, n_cat, motor, hilos, reportar):
    sis = sistema(Wa, perfiles, n_cat)
    d = sis["n_familias"]
    u = np.full(d, 2 * d - 4)
    u[0] = 0                                                 # perfiles exactos
    t0 = time.time()
    x = _lp(sis["A"], sis["rhs"], sis["costo"], motor, hilos)
    t_lp = time.time() - t0
    z, hist = redondeo_iterativo(sis, x, u, motor, hilos, reportar=reportar)
    Y = sis["F"].copy()
    Y[sis["pi"], sis["mi"]] += z
    Y, reparadas = reparar_filas(Y, Wa, mu)
    return Y, {"celdas_libres": int(len(z)), "segundos_lp": t_lp, "vueltas": len(hist), "filas_reparadas": reparadas,
               "cota": int(2 * d - 4)}


def redondear(W, mu, n, perfiles, n_cat, motor="highs", hilos=0, partes=1, semilla=0, reportar=None):
    # W (P, M) >= 0 con filas ~ mu y columnas ~ n. Devuelve (Y entera (P, M), info).
    # partes > 1 (grupos muy grandes): los perfiles se reparten al azar en `partes` y cada parte se redondea por
    # separado; los perfiles siguen exactos y la cota de unidades y bloques se suma entre partes
    mu = np.asarray(mu, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    t0 = time.time()
    Wa, _ = ajustar_margenes(W, mu, n)
    if np.abs(Wa.sum(axis=1) - mu).max() > 1e-9:
        # con muchos ceros estructurales el ajuste de filas y columnas puede no converger: se dejan los perfiles
        # exactos y los totales por unidad pasan a ser los de Wa
        f = Wa.sum(axis=1)
        Wa *= np.divide(mu, f, out=np.zeros_like(f), where=f > 0)[:, None]
    if partes == 1:
        Y, info = _redondear_parte(Wa, mu, perfiles, n_cat, motor, hilos, reportar)
        infos = [info]
    else:
        g = np.random.default_rng(semilla).integers(0, partes, len(mu))
        Y = np.zeros(Wa.shape, dtype=np.int64)
        infos = []
        for k in range(partes):
            sel = np.flatnonzero(g == k)
            Y[sel], info = _redondear_parte(Wa[sel], mu[sel], perfiles[sel], n_cat, motor, hilos, reportar)
            infos.append(info)
    dev = {"perfiles": float(np.abs(Y.sum(axis=1) - mu).max()),
           "unidades": float(np.abs(Y.sum(axis=0) - Wa.sum(axis=0)).max())}
    for j, C in enumerate(n_cat):
        dev[j] = float(np.abs(_indicadora(perfiles[:, j], C) @ (Y - Wa)).max())
    cota = sum(i["cota"] for i in infos)
    return Y, {"segundos": time.time() - t0, "partes": partes, "celdas_libres": sum(i["celdas_libres"] for i in infos),
               "vueltas": sum(i["vueltas"] for i in infos), "filas_reparadas": sum(i["filas_reparadas"] for i in infos),
               "cota": cota, "desviacion": dev, "perfiles_exactos": bool((Y.sum(axis=1) == np.round(mu)).all()),
               "cumple_cota": bool(dev["perfiles"] == 0 and max(v for k, v in dev.items() if k != "perfiles")
                                   <= cota + 1e-6)}
