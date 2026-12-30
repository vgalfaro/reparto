"""Preparación de un grupo: perfiles del microdato y marginales por unidad, con sus chequeos de consistencia."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

CONTENEDOR = "__sin_unidad__"


@dataclass
class Grupo:
    clave: object                 # identificador del grupo (por ejemplo, la comuna)
    unidades: np.ndarray          # (M,) identificadores de las unidades (columnas)
    n: np.ndarray                 # (M,) total publicado de cada unidad
    bloques: list                 # [Bloque]
    perfiles: np.ndarray          # (P, B) categoría de cada perfil en cada bloque
    mu: np.ndarray                # (P,) personas por perfil
    perfil_de_persona: np.ndarray  # (N,) perfil de cada fila del microdato del grupo
    indice: pd.Index              # índice de las filas del microdato del grupo
    nus: list                     # por bloque, (C + 1, M) conteos publicados (NaN = enmascarado); última fila = resto
    contenedor: bool              # se agregó una unidad para personas sin unidad publicada

    @property
    def N(self):
        return int(self.mu.sum())


def construir_perfiles(codigos):
    # codigos: (N, B) enteros. Perfiles únicos (P, B), perfil de cada persona (N,), personas por perfil (P,)
    perfiles, inv, mu = np.unique(codigos, axis=0, return_inverse=True, return_counts=True)
    return perfiles, inv.reshape(-1), mu


def preparar_grupo(clave, microdato, marginales, bloques, unidad, total, sobrantes="error"):
    # microdato: filas del grupo; marginales: una fila por unidad del grupo.
    # sobrantes: qué hacer si el microdato tiene más personas que la suma de los totales publicados:
    #   "error" o "contenedor" (se agrega una unidad sin marginales que recibe la diferencia)
    marginales = marginales.sort_values(unidad)
    if marginales[unidad].duplicated().any():
        raise ValueError(f"grupo {clave!r}: unidades repetidas en la tabla de marginales")
    n = marginales[total].to_numpy(dtype=np.float64)
    if np.isnan(n).any():
        raise ValueError(f"grupo {clave!r}: hay unidades sin total publicado ({total!r})")
    N = len(microdato)
    dif = N - int(round(n.sum()))
    unidades = marginales[unidad].to_numpy()
    nus = []
    for b in bloques:
        pub = marginales[b.columnas].to_numpy(dtype=np.float64).T          # (C, M)
        nus.append(np.vstack([pub, n - pub.sum(axis=0)]))                   # resto: NaN si alguna celda está enmascarada
    contenedor = False
    if dif < 0:
        raise ValueError(f"grupo {clave!r}: los totales publicados suman {int(n.sum())} y el microdato tiene {N} "
                         f"personas; no hay cómo repartir personas que no existen")
    if dif > 0:
        if sobrantes != "contenedor":
            raise ValueError(f"grupo {clave!r}: el microdato tiene {dif} personas más que la suma de los totales "
                             f"publicados; usar sobrantes='contenedor' para agregarlas en una unidad aparte")
        contenedor = True
        unidades = np.append(unidades.astype(object), CONTENEDOR)
        n = np.append(n, dif)
        nus = [np.hstack([nu, np.full((nu.shape[0], 1), np.nan)]) for nu in nus]
    for b, nu in zip(bloques, nus):
        neg = nu[-1] < -1e-9
        if neg.any():
            raise ValueError(f"grupo {clave!r}, bloque {b.nombre!r}: en {int(neg.sum())} unidades las categorías "
                             f"publicadas suman más que el total")
    cods = np.column_stack([b.codigos(microdato) for b in bloques])
    perfiles, perfil_de_persona, mu = construir_perfiles(cods)
    return Grupo(clave, unidades, n, list(bloques), perfiles, mu.astype(np.float64), perfil_de_persona,
                 microdato.index, nus, contenedor)


def consistencia(grupo):
    # Por bloque y categoría: personas en el microdato contra la suma publicada en las unidades sin enmascarar.
    # Si una categoría no tiene celdas enmascaradas, las dos cifras deben coincidir; si no, el ajuste no puede
    # cumplir todo a la vez (el IPF no converge). Devuelve las filas con diferencia
    filas = []
    for j, (b, nu) in enumerate(zip(grupo.bloques, grupo.nus)):
        en_micro = np.bincount(grupo.perfiles[:, j], weights=grupo.mu, minlength=nu.shape[0])
        for c, nombre in enumerate(b.nombres_categorias):
            enmasc = int(np.isnan(nu[c]).sum())
            publicado = float(np.nansum(nu[c]))
            mal = (publicado - en_micro[c] > 1e-6) if enmasc else abs(publicado - en_micro[c]) > 1e-6
            if mal:
                filas.append({"grupo": grupo.clave, "bloque": b.nombre, "categoria": nombre,
                              "microdato": float(en_micro[c]), "publicado": publicado, "celdas_enmascaradas": enmasc})
    return pd.DataFrame(filas, columns=["grupo", "bloque", "categoria", "microdato", "publicado",
                                        "celdas_enmascaradas"])
