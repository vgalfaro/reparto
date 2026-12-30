"""Guardar y cargar una desagregación en disco, sin necesidad de volver a correr el IPF ni el redondeo.

Estructura del directorio:

    meta.json            versión, bloques (columnas y nombres de categorías), grupos e info de cada corrida
    perfiles.parquet     grupo, perfil, una columna por bloque (categoría del perfil), mu (personas del perfil)
    Y.parquet            tabla redondeada en formato largo: grupo, perfil, unidad, conteo (solo conteos > 0)
    W.parquet            tabla fraccional del IPF: grupo, perfil, unidad, valor (solo valores > 1e-9; opcional)
    unidades.parquet     grupo, unidad, total publicado y las columnas de marginales publicadas (NaN = enmascarada)
    personas.parquet     grupo, indice (fila del microdato), perfil; permite asignar() sin el microdato (opcional)
    inconsistencias.csv  diferencias entre microdato y marginales detectadas al correr

La matriz Y de un grupo se reconstruye como Y[perfil, unidad] = conteo. Con perfiles.parquet y Y.parquet se puede
calcular cualquier cruce por unidad sin el paquete (sumar `conteo` por unidad y las columnas de los bloques).
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .datos import Grupo

VERSION_FORMATO = 1


@dataclass
class BloqueGuardado:
    """Bloque leído de disco: conserva columnas y nombres de categorías, pero no las reglas sobre el microdato."""
    nombre: str
    columnas: list
    nombres_categorias: list


def _json(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def _clave_json(clave):
    return clave.item() if isinstance(clave, np.generic) else clave


def guardar(res, directorio, W=True, personas=True):
    """Guarda una Desagregacion. W=False omite la tabla fraccional; personas=False omite el vínculo con el
    microdato (entonces la desagregación cargada no puede usar asignar())."""
    d = Path(directorio)
    d.mkdir(parents=True, exist_ok=True)
    nombres = [b.nombre for b in res.bloques]
    for b in res.bloques:
        if len(set(b.nombres_categorias)) != len(b.nombres_categorias):
            raise ValueError(f"bloque {b.nombre!r}: hay nombres de categoría repetidos; no se puede guardar")
    perf, ys, ws, uns, pers, grupos = [], [], [], [], [], []
    for r in res:
        g = r.grupo
        P = len(g.mu)
        f = {"grupo": [g.clave] * P, "perfil": np.arange(P)}
        for j, b in enumerate(res.bloques):
            f[b.nombre] = pd.Categorical.from_codes(g.perfiles[:, j], categories=b.nombres_categorias)
        f["mu"] = g.mu.astype(np.int64)
        perf.append(pd.DataFrame(f))
        if r.Y is not None:
            p, m = np.nonzero(r.Y)
            ys.append(pd.DataFrame({"grupo": [g.clave] * len(p), "perfil": p, "unidad": g.unidades[m],
                                    "conteo": np.asarray(r.Y)[p, m].astype(np.int64)}))
        if W:
            Wd = np.asarray(r.W)
            p, m = np.nonzero(Wd > 1e-9)
            ws.append(pd.DataFrame({"grupo": [g.clave] * len(p), "perfil": p, "unidad": g.unidades[m],
                                    "valor": Wd[p, m]}))
        u = {"grupo": [g.clave] * len(g.unidades), "unidad": g.unidades, "total": g.n}
        for b, nu in zip(res.bloques, g.nus):
            for c, col in enumerate(b.columnas):
                u[col] = nu[c]
        uns.append(pd.DataFrame(u))
        if personas and g.perfil_de_persona is not None:
            pers.append(pd.DataFrame({"grupo": [g.clave] * len(g.indice), "indice": np.asarray(g.indice),
                                      "perfil": g.perfil_de_persona}))
        grupos.append({"clave": _clave_json(g.clave), "contenedor": bool(g.contenedor), "redondeado": r.Y is not None,
                       "info": r.info})
    pd.concat(perf, ignore_index=True).to_parquet(d / "perfiles.parquet", index=False)
    pd.concat(uns, ignore_index=True).to_parquet(d / "unidades.parquet", index=False)
    if ys:
        pd.concat(ys, ignore_index=True).to_parquet(d / "Y.parquet", index=False)
    if ws:
        pd.concat(ws, ignore_index=True).to_parquet(d / "W.parquet", index=False)
    if pers:
        pd.concat(pers, ignore_index=True).to_parquet(d / "personas.parquet", index=False)
    res.inconsistencias.to_csv(d / "inconsistencias.csv", index=False)
    from . import __version__
    meta = {"formato": VERSION_FORMATO, "version_paquete": __version__,
            "bloques": [{"nombre": b.nombre, "columnas": list(b.columnas),
                         "categorias": list(b.nombres_categorias)} for b in res.bloques],
            "grupos": grupos, "W": bool(W), "personas": bool(pers)}
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=_json), encoding="utf-8")
    return d


def es_corrida(directorio):
    return (Path(directorio) / "meta.json").exists()


def corridas(directorio):
    """Subdirectorios con una desagregación guardada (por ejemplo, una por comuna en una corrida nacional). Si el
    propio directorio es una corrida, lo devuelve solo a él."""
    d = Path(directorio)
    if es_corrida(d):
        return [d]
    subs = sorted(x for x in d.iterdir() if x.is_dir() and es_corrida(x)) if d.is_dir() else []
    if not subs:
        raise FileNotFoundError(f"{d} no contiene una desagregación guardada (meta.json) ni subdirectorios con una")
    return subs


def cargar(directorio, W=True):
    """Lee una desagregación guardada. Devuelve una Desagregacion con tabla(), cruce(), diagnostico() y, si se
    guardó el vínculo con el microdato, asignar(). W=False no lee la tabla fraccional (ahorra memoria).
    Si `directorio` contiene varias corridas (una por grupo, como las que escribe desagregar_a_disco), las junta
    todas en memoria; para el país completo conviene recorrerlas de a una con corridas()."""
    from .resultado import Desagregacion
    subs = corridas(directorio)
    if len(subs) == 1:
        return _cargar_una(subs[0], W)
    partes = [_cargar_una(x, W) for x in subs]
    ref = [(b.nombre, b.columnas, b.nombres_categorias) for b in partes[0].bloques]
    grupos = {}
    for x, r in zip(subs, partes):
        if [(b.nombre, b.columnas, b.nombres_categorias) for b in r.bloques] != ref:
            raise ValueError(f"{x}: los bloques no coinciden con los de {subs[0]}")
        for clave, rg in r.grupos.items():
            if clave in grupos:
                raise ValueError(f"el grupo {clave!r} aparece en más de una corrida")
            grupos[clave] = rg
    incs = [r.inconsistencias for r in partes if len(r.inconsistencias)]
    return Desagregacion(grupos, partes[0].bloques, pd.concat(incs, ignore_index=True) if incs else pd.DataFrame())


def _cargar_una(d, W=True):
    from .resultado import Desagregacion, ResultadoGrupo
    d = Path(d)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    if meta.get("formato") != VERSION_FORMATO:
        raise ValueError(f"formato {meta.get('formato')!r} no soportado (se espera {VERSION_FORMATO})")
    bloques = [BloqueGuardado(b["nombre"], b["columnas"], b["categorias"]) for b in meta["bloques"]]
    perf = pd.read_parquet(d / "perfiles.parquet")
    uns = pd.read_parquet(d / "unidades.parquet")
    Yl = pd.read_parquet(d / "Y.parquet") if (d / "Y.parquet").exists() else None
    Wl = pd.read_parquet(d / "W.parquet") if W and meta["W"] and (d / "W.parquet").exists() else None
    pers = pd.read_parquet(d / "personas.parquet") if meta["personas"] else None
    porg = lambda df: {} if df is None else dict(tuple(df.groupby("grupo", sort=False)))
    perf_g, uns_g, Y_g, W_g, pers_g = map(porg, (perf, uns, Yl, Wl, pers))
    claves = {str(k): k for k in perf_g}
    resultados = {}
    for gm in meta["grupos"]:
        clave = claves.get(str(gm["clave"]), gm["clave"])
        pf = perf_g[clave].sort_values("perfil")
        un = uns_g[clave]
        unidades = un["unidad"].to_numpy()
        if gm["contenedor"]:
            unidades = unidades.astype(object)
        pos = {u: i for i, u in enumerate(unidades)}
        P, M = len(pf), len(unidades)
        perfiles = np.column_stack([pf[b.nombre].cat.codes.to_numpy(np.int64) for b in bloques])
        n = un["total"].to_numpy(np.float64)
        nus = []
        for b in bloques:
            pub = un[b.columnas].to_numpy(np.float64).T
            nus.append(np.vstack([pub, n - pub.sum(axis=0)]))
        if gm["contenedor"]:
            for nu in nus:
                nu[:, -1] = np.nan

        def densa(df, col, tipo):
            A = np.zeros((P, M), dtype=tipo)
            if df is not None:
                A[df["perfil"].to_numpy(), df["unidad"].map(pos).to_numpy()] = df[col].to_numpy()
            return A
        Y = densa(Y_g.get(clave), "conteo", np.int64) if gm["redondeado"] else None
        Wm = densa(W_g.get(clave), "valor", np.float64) if Wl is not None else None
        pg = pers_g.get(clave)
        g = Grupo(clave, unidades, n, bloques, perfiles, pf["mu"].to_numpy(np.float64),
                  None if pg is None else pg["perfil"].to_numpy(np.int64),
                  None if pg is None else pd.Index(pg["indice"].to_numpy()), nus, gm["contenedor"])
        resultados[clave] = ResultadoGrupo(g, Wm, Y, gm["info"])
    inc_path = d / "inconsistencias.csv"
    try:
        inc = pd.read_csv(inc_path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        inc = pd.DataFrame()
    return Desagregacion(resultados, bloques, inc)
