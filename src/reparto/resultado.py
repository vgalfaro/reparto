"""Resultado de un grupo y de la desagregación completa."""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .datos import Grupo


def _indicadora(cod, C):
    return sp.csr_matrix((np.ones(len(cod)), (cod, np.arange(len(cod)))), shape=(C, len(cod)))


@dataclass
class ResultadoGrupo:
    grupo: Grupo
    W: np.ndarray                     # (P, M) fraccional
    Y: np.ndarray | None              # (P, M) entera (None si no se redondeó)
    info: dict = field(default_factory=dict)

    def _tabla_base(self, entero):
        if entero:
            if self.Y is None:
                raise ValueError("no hay tabla entera: correr con redondear=True o pedir entero=False")
            return self.Y
        if self.W is None:
            raise ValueError("no hay tabla fraccional W (se cargó sin W); pedir entero=True")
        return self.W

    def tabla(self, bloques, entero=True, incluir_ceros=False):
        # Conteos por unidad y combinación de categorías de `bloques` (lista de nombres), en formato largo
        g = self.grupo
        nombres = [b.nombre for b in g.bloques]
        idx = [nombres.index(b) for b in bloques]
        combos, cual = np.unique(g.perfiles[:, idx], axis=0, return_inverse=True)
        T = _indicadora(cual.reshape(-1), len(combos)) @ self._tabla_base(entero)       # (G, M)
        T = np.asarray(T)
        gi, mi = np.nonzero(T) if not incluir_ceros else np.indices(T.shape).reshape(2, -1)
        out = {"grupo": g.clave, "unidad": g.unidades[mi]}
        for k, j in enumerate(idx):
            etiquetas = np.array(g.bloques[j].nombres_categorias, dtype=object)
            out[nombres[j]] = etiquetas[combos[gi, k]]
        out["conteo"] = T[gi, mi]
        return pd.DataFrame(out)

    def cruce(self, bloque1, bloque2, entero=True):
        return self.tabla([bloque1, bloque2], entero)

    def asignar(self, semilla=0):
        # Una unidad para cada persona del microdato del grupo, coherente con Y: las Y[p, m] personas del perfil p
        # van a la unidad m. Dentro de un perfil las personas son indistinguibles y el reparto es al azar
        if self.Y is None:
            raise ValueError("asignar requiere la tabla entera (redondear=True)")
        g = self.grupo
        if g.perfil_de_persona is None:
            raise ValueError("asignar requiere el vínculo con el microdato (guardar con personas=True)")
        rng = np.random.default_rng(semilla)
        orden = np.argsort(g.perfil_de_persona, kind="stable")
        inicio = np.r_[0, np.cumsum(np.bincount(g.perfil_de_persona, minlength=len(g.mu)))]
        unidad = np.empty(len(orden), dtype=object)
        for p in range(len(g.mu)):
            personas = orden[inicio[p]:inicio[p + 1]]
            destinos = np.repeat(g.unidades, self.Y[p])
            unidad[rng.permutation(personas)] = destinos
        return pd.Series(unidad, index=g.indice, name="unidad")

    def diagnostico(self):
        # Desviaciones frente a lo publicado (no frente a W): por familia de restricciones, máximo y medio
        g = self.grupo
        filas = []
        for nombre, S in (("W", self.W), ("Y", self.Y)):
            if S is None:
                continue
            S = np.asarray(S, dtype=np.float64)
            d = np.abs(S.sum(axis=1) - g.mu)
            filas.append({"tabla": nombre, "restriccion": "perfiles", "max": d.max(), "medio": d.mean()})
            d = np.abs(S.sum(axis=0) - g.n)
            filas.append({"tabla": nombre, "restriccion": "totales por unidad", "max": d.max(), "medio": d.mean()})
            for j, (b, nu) in enumerate(zip(g.bloques, g.nus)):
                d = np.abs(np.asarray(_indicadora(g.perfiles[:, j], nu.shape[0]) @ S) - nu)[~np.isnan(nu)]
                if len(d):
                    filas.append({"tabla": nombre, "restriccion": b.nombre, "max": d.max(), "medio": d.mean()})
        out = pd.DataFrame(filas)
        out.insert(0, "grupo", g.clave)
        return out


class Desagregacion:
    """Resultados de todos los grupos. Se accede a un grupo con res[clave]."""

    def __init__(self, resultados: dict, bloques, inconsistencias: pd.DataFrame):
        self.grupos = resultados
        self.bloques = bloques
        self.inconsistencias = inconsistencias

    def __getitem__(self, clave):
        return self.grupos[clave]

    def __iter__(self):
        return iter(self.grupos.values())

    def __len__(self):
        return len(self.grupos)

    def tabla(self, bloques, entero=True, incluir_ceros=False):
        return pd.concat([r.tabla(bloques, entero, incluir_ceros) for r in self], ignore_index=True)

    def cruce(self, bloque1, bloque2, entero=True):
        return self.tabla([bloque1, bloque2], entero)

    def asignar(self, semilla=0):
        return pd.concat([r.asignar(semilla) for r in self])

    def diagnostico(self):
        return pd.concat([r.diagnostico() for r in self], ignore_index=True)

    def guardar(self, directorio, W=True, personas=True):
        """Guarda la desagregación (Y, W, perfiles, marginales) en `directorio`; se lee con reparto.cargar."""
        from .almacen import guardar
        return guardar(self, directorio, W=W, personas=personas)

    def distribuciones(self, ordenes=(2,), bloques=None, cruces=None, entero=True, incluir_ceros=False,
                       salida=None, formato="parquet"):
        """Cruces por unidad de todas las combinaciones de `ordenes` bloques (ver reparto.distribuciones)."""
        from .distribuciones import distribuciones
        return distribuciones(self, ordenes=ordenes, bloques=bloques, cruces=cruces, entero=entero,
                              incluir_ceros=incluir_ceros, salida=salida, formato=formato)

    def resumen(self):
        filas = []
        for r in self:
            g, i = r.grupo, r.info
            filas.append({"grupo": g.clave, "personas": g.N, "unidades": len(g.unidades), "perfiles": len(g.mu),
                          "ipf_convergio": i.get("ipf", {}).get("convergio"),
                          "ipf_iteraciones": i.get("ipf", {}).get("iteraciones"),
                          "redondeo_cumple_cota": i.get("redondeo", {}).get("cumple_cota"),
                          "perfiles_exactos": i.get("redondeo", {}).get("perfiles_exactos"),
                          "segundos_ipf": i.get("ipf", {}).get("segundos"),
                          "segundos_redondeo": i.get("redondeo", {}).get("segundos"), "segundos": i.get("segundos")})
        return pd.DataFrame(filas)
