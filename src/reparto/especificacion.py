"""Cómo se relaciona el microdato con las columnas de marginales.

Un *bloque* es una variable (o una combinación de variables) del microdato cuyos conteos por unidad están publicados
en la tabla de marginales, una columna por categoría. Las personas que no caen en ninguna categoría publicada van a
la categoría implícita "resto", cuyo conteo por unidad es total - suma de las publicadas.

Ejemplo:

    Bloque("sexo", variable="sexo", categorias={"n_hombres": [1], "n_mujeres": [2]})
    Bloque("edad", variable="edad", categorias={"n_0_14": range(0, 15), "n_15_64": range(15, 65), "n_65_mas": range(65, 130)})
    Bloque("analfabetismo", categorias={"n_analfabetos": lambda df: (df["edad"] >= 15) & (df["lee"] == 2)})

Cada categoría se define con una lista de códigos de `variable` o con una función que recibe el microdato y devuelve
un vector booleano (para condiciones sobre varias variables). Una persona no puede caer en dos categorías del mismo
bloque.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

RESTO = "resto"


@dataclass
class Bloque:
    nombre: str
    categorias: dict                      # columna de marginales -> códigos de `variable` o función(df) -> bool
    variable: str | None = None
    etiquetas: dict = field(default_factory=dict)   # opcional: columna -> nombre legible de la categoría

    def __post_init__(self):
        if not self.categorias:
            raise ValueError(f"el bloque {self.nombre!r} no tiene categorías")
        for col, regla in self.categorias.items():
            if not callable(regla) and self.variable is None:
                raise ValueError(f"bloque {self.nombre!r}, categoría {col!r}: con una lista de códigos hay que "
                                 f"indicar `variable`")

    @property
    def columnas(self):
        return list(self.categorias)

    @property
    def nombres_categorias(self):
        # nombres de las C + 1 categorías (la última es el resto)
        return [self.etiquetas.get(c, c) for c in self.columnas] + [RESTO]

    def codigos(self, microdato: pd.DataFrame) -> np.ndarray:
        # Categoría de cada persona: 0..C-1 = categorías publicadas, C = resto
        C = len(self.categorias)
        cod = np.full(len(microdato), C, dtype=np.int64)
        asignada = np.zeros(len(microdato), dtype=bool)
        for c, (col, regla) in enumerate(self.categorias.items()):
            if callable(regla):
                m = np.asarray(regla(microdato), dtype=bool)
            else:
                if self.variable not in microdato:
                    raise KeyError(f"bloque {self.nombre!r}: el microdato no tiene la variable {self.variable!r}")
                m = microdato[self.variable].isin(list(regla)).to_numpy()
            if (m & asignada).any():
                raise ValueError(f"bloque {self.nombre!r}: {int((m & asignada).sum())} personas caen en la categoría "
                                 f"{col!r} y en otra anterior; las categorías de un bloque deben ser excluyentes")
            cod[m] = c
            asignada |= m
        return cod


def validar_bloques(bloques, marginales: pd.DataFrame):
    nombres = [b.nombre for b in bloques]
    if len(set(nombres)) != len(nombres):
        raise ValueError("hay bloques con el mismo nombre")
    faltan = [c for b in bloques for c in b.columnas if c not in marginales]
    if faltan:
        raise KeyError(f"columnas de categorías que no están en la tabla de marginales: {faltan}")
    repetidas = pd.Series([c for b in bloques for c in b.columnas]).value_counts()
    if (repetidas > 1).any():
        raise ValueError(f"columnas usadas en más de un bloque: {list(repetidas[repetidas > 1].index)}")
