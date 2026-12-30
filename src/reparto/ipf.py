"""Ajuste proporcional iterativo (IPF / raking) sobre perfiles.

Busca W[p, m] >= 0 con
    sum_m W[p, m] = mu_p                                  (conteo de cada perfil en el grupo)
    sum_p W[p, m] = n_m                                   (total de cada unidad)
    sum_{p: perfil p tiene categoría c en el bloque k} W[p, m] = nu_k[c, m]   (marginales publicados; NaN = libre)
partiendo de una semilla uniforme, así que el resultado es la tabla de máxima entropía (mínima divergencia de
Kullback-Leibler a la uniforme) que cumple las restricciones (Csiszár, 1975).

Convergencia: toda celda restringida con |error| <= max(tol, tol_rel * n_m) y toda fila con
|error| <= max(tol, tol_rel * mu_p).
"""
import time

import numpy as np
import scipy.sparse as sp


def _indicadora(cod, C):
    return sp.csr_matrix((np.ones(len(cod)), (cod, np.arange(len(cod)))), shape=(C, len(cod)))


def errores(W, mu, n, perfiles, nus):
    # Error absoluto máximo por restricción: {"perfiles", "unidades", <bloque j>}
    W = np.asarray(W, dtype=np.float64)
    e = {"perfiles": float(np.abs(W.sum(axis=1) - mu).max()), "unidades": float(np.abs(W.sum(axis=0) - n).max())}
    for j, nu in enumerate(nus):
        d = np.abs(_indicadora(perfiles[:, j], nu.shape[0]) @ W - nu)
        e[j] = float(np.nanmax(d)) if np.isfinite(d).any() else 0.0
    return e


def ipf(mu, n, perfiles, nus, tol=0.1, tol_rel=1e-4, max_iter=20000, cada=10, W0=None, motor="cpu",
        reportar=None):
    # Devuelve (W (P, M) float64, info)
    if motor == "gpu":
        return _ipf_gpu(mu, n, perfiles, nus, tol, tol_rel, max_iter, cada, W0, reportar)
    if motor != "cpu":
        raise ValueError(f"motor de IPF desconocido: {motor!r} (usar 'cpu' o 'gpu')")
    P, M = perfiles.shape[0], len(n)
    mu = np.asarray(mu, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    nus = [np.asarray(nu, dtype=np.float64) for nu in nus]
    E = [_indicadora(perfiles[:, j], nu.shape[0]) for j, nu in enumerate(nus)]
    libres = [np.isnan(nu) for nu in nus]
    W = np.ones((P, M)) if W0 is None else np.asarray(W0, dtype=np.float64).copy()
    perm_celda = np.maximum(tol, tol_rel * n)[None, :]
    perm_fila = np.maximum(tol, tol_rel * mu)
    t0 = time.time()

    def relativo():
        r = [np.max(np.abs(W.sum(axis=1) - mu) / perm_fila), np.max(np.abs(W.sum(axis=0) - n) / perm_celda[0])]
        for E_k, nu, libre in zip(E, nus, libres):
            d = np.abs(E_k @ W - nu) / perm_celda
            r.append(np.max(d[~libre]) if (~libre).any() else 0.0)
        return float(max(r))

    rel, it = np.inf, 0
    for it in range(1, max_iter + 1):
        f = W.sum(axis=1)
        W *= np.divide(mu, f, out=np.ones_like(f), where=f > 0)[:, None]
        for j, (E_k, nu, libre) in enumerate(zip(E, nus, libres)):
            S = E_k @ W
            r = np.divide(nu, S, out=np.ones_like(S), where=(S > 0) & ~libre)
            r[libre] = 1.0
            W *= r[perfiles[:, j], :]
        g = W.sum(axis=0)
        W *= np.divide(n, g, out=np.ones_like(g), where=g > 0)[None, :]
        if it % cada == 0:
            rel = relativo()
            if reportar:
                reportar(f"IPF it {it}: error relativo a lo permitido {rel:.3f} ({time.time() - t0:.0f} s)")
            if rel <= 1:
                break
    rel = relativo()
    return W, {"iteraciones": it, "convergio": rel <= 1, "error_relativo": rel, "segundos": time.time() - t0}


_KERNELS = r'''
#define MAX_CAT 64
extern "C" __global__ void suma_categoria(const float* W, const int* cod, double* S, int P, int M, int C, int L) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    double acc[MAX_CAT];
    for (int c = 0; c < C; c++) acc[c] = 0.0;
    int p0 = blockIdx.y * L, p1 = min(P, p0 + L);
    for (int p = p0; p < p1; p++) acc[cod[p]] += (double)W[(long long)p * M + m];
    for (int c = 0; c < C; c++) if (acc[c] != 0.0) atomicAdd(&S[(long long)c * M + m], acc[c]);
}
extern "C" __global__ void multiplicar(float* W, const float* r, const int* cod, long long n, int M) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { long long p = i / M; W[i] *= r[(long long)cod[p] * M + (i - p * M)]; }
}
'''


def _ipf_gpu(mu, n, perfiles, nus, tol, tol_rel, max_iter, cada, W0, reportar, L=256):
    # Mismas actualizaciones que la versión en CPU, con W en float32 en la GPU (cupy) y sumas en doble precisión.
    # Útil para grupos grandes (cientos de miles de perfiles por miles de unidades)
    try:
        import cupy as cp
    except ImportError as e:
        raise ImportError("motor_ipf='gpu' requiere cupy (pip install cupy-cuda12x)") from e
    mod = cp.RawModule(code=_KERNELS)
    k_suma, k_mult = mod.get_function("suma_categoria"), mod.get_function("multiplicar")
    P, M = perfiles.shape[0], len(n)
    if max(nu.shape[0] for nu in nus) > 64:
        raise ValueError("motor_ipf='gpu' admite hasta 63 categorías por bloque; usar motor_ipf='cpu'")
    cods = [cp.asarray(perfiles[:, j].astype(np.int32)) for j in range(perfiles.shape[1])]
    nu_g = [cp.asarray(nu, dtype=cp.float64) for nu in nus]
    libre_g = [cp.isnan(nu) for nu in nu_g]
    mu_g = cp.asarray(mu, dtype=cp.float64)[:, None]
    n_g = cp.asarray(n, dtype=cp.float64)[None, :]
    W = cp.ones((P, M), dtype=cp.float32) if W0 is None else cp.asarray(W0, dtype=cp.float32)
    tot = P * M
    g_suma, g_mult = ((M + 127) // 128, (P + L - 1) // L), ((tot + 255) // 256,)
    perm_celda = cp.maximum(tol, tol_rel * n_g)
    perm_fila = cp.maximum(tol, tol_rel * mu_g)
    t0 = time.time()

    def suma(cod, C):
        S = cp.zeros((C, M), dtype=cp.float64)
        k_suma(g_suma, (128,), (W, cod, S, np.int32(P), np.int32(M), np.int32(C), np.int32(L)))
        return S

    def relativo():
        r = [float((cp.abs(W.sum(axis=1, keepdims=True, dtype=cp.float64) - mu_g) / perm_fila).max()),
             float((cp.abs(W.sum(axis=0, keepdims=True, dtype=cp.float64) - n_g) / perm_celda).max())]
        for cod, nu in zip(cods, nu_g):
            d = cp.abs(suma(cod, nu.shape[0]) - nu) / perm_celda
            r.append(float(cp.nanmax(d)) if bool(cp.isfinite(d).any()) else 0.0)
        return max(r)

    rel, it = np.inf, 0
    for it in range(1, max_iter + 1):
        f = W.sum(axis=1, keepdims=True, dtype=cp.float64)
        W *= cp.where(f > 0, mu_g / cp.where(f > 0, f, 1.0), 1.0).astype(cp.float32)
        for cod, nu, libre in zip(cods, nu_g, libre_g):
            S = suma(cod, nu.shape[0])
            r = cp.where((S > 0) & ~libre, nu / cp.where(S > 0, S, 1.0), 1.0).astype(cp.float32)
            k_mult(g_mult, (256,), (W, r, cod, np.int64(tot), np.int32(M)))
        g = W.sum(axis=0, keepdims=True, dtype=cp.float64)
        W *= cp.where(g > 0, n_g / cp.where(g > 0, g, 1.0), 1.0).astype(cp.float32)
        if it % cada == 0:
            rel = relativo()
            if reportar:
                reportar(f"IPF (GPU) it {it}: error relativo a lo permitido {rel:.3f} ({time.time() - t0:.0f} s)")
            if rel <= 1:
                break
    rel = relativo()
    return cp.asnumpy(W).astype(np.float64), {"iteraciones": it, "convergio": rel <= 1, "error_relativo": rel,
                                              "segundos": time.time() - t0}
