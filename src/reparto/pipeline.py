"""Función principal: microdato + marginales -> tabla desagregada por unidad."""
import shutil
import time
import traceback
import warnings
from pathlib import Path

import pandas as pd

from .datos import consistencia, preparar_grupo
from .especificacion import validar_bloques
from .ipf import ipf
from .redondeo import redondear
from .resultado import Desagregacion, ResultadoGrupo


def desagregar(microdato: pd.DataFrame, marginales: pd.DataFrame, bloques, grupo: str, unidad: str,
               total: str = "n", grupos=None, redondeo: bool = True, sobrantes: str = "error",
               motor_ipf: str = "cpu", motor_lp: str = "highs", hilos: int = 0, tol: float = 0.1,
               tol_rel: float = 1e-4, max_iter: int = 20000, partes: int = 1, reportar=None) -> Desagregacion:
    """Estima, en cada unidad, la distribución conjunta de los bloques.

    microdato:  una fila por persona, con la columna `grupo` y las variables que usan los bloques.
    marginales: una fila por unidad, con las columnas `grupo`, `unidad`, `total` y una columna por categoría
                publicada de cada bloque (NaN = conteo enmascarado, sin restricción).
    bloques:    lista de Bloque (ver reparto.Bloque).
    grupos:     subconjunto de grupos a procesar (por defecto, todos los del microdato).
    redondeo:   además de la tabla fraccional W, calcula la tabla entera Y.
    sobrantes:  "error" o "contenedor" si el microdato tiene más personas que la suma de los totales de un grupo.
    motor_ipf:  "cpu" o "gpu" (cupy).  motor_lp: "highs" (scipy) o "gurobi".
    tol, tol_rel: criterio de convergencia del IPF (personas y fracción del tamaño de la unidad).
    partes:     > 1 divide los perfiles al azar para redondear grupos muy grandes por partes.
    """
    validar_bloques(bloques, marginales)
    for col in (grupo, unidad, total):
        if col not in marginales:
            raise KeyError(f"la tabla de marginales no tiene la columna {col!r}")
    if grupo not in microdato:
        raise KeyError(f"el microdato no tiene la columna {grupo!r}")
    claves = sorted(microdato[grupo].unique()) if grupos is None else list(grupos)
    por_grupo_m = dict(tuple(marginales.groupby(grupo)))
    por_grupo_p = dict(tuple(microdato.groupby(grupo)))
    resultados, inconsistencias = {}, []
    for i, clave in enumerate(claves):
        t0 = time.time()
        if clave not in por_grupo_m:
            raise KeyError(f"el grupo {clave!r} no tiene unidades en la tabla de marginales")
        g = preparar_grupo(clave, por_grupo_p[clave], por_grupo_m[clave], bloques, unidad, total, sobrantes)
        inc = consistencia(g)
        if len(inc):
            inconsistencias.append(inc)
            warnings.warn(f"grupo {clave!r}: {len(inc)} categorías donde el microdato y la suma publicada no "
                          f"coinciden; el ajuste no podrá cumplir todo (ver Desagregacion.inconsistencias)")
        W, info_ipf = ipf(g.mu, g.n, g.perfiles, g.nus, tol=tol, tol_rel=tol_rel, max_iter=max_iter,
                          motor=motor_ipf, reportar=reportar)
        info = {"ipf": info_ipf}
        Y = None
        if redondeo:
            Y, info["redondeo"] = redondear(W, g.mu, g.n, g.perfiles, [nu.shape[0] for nu in g.nus], motor=motor_lp,
                                            hilos=hilos, partes=partes, reportar=reportar)
        info["segundos"] = time.time() - t0
        resultados[clave] = ResultadoGrupo(g, W, Y, info)
        if reportar:
            reportar(f"[{i + 1}/{len(claves)}] grupo {clave}: {g.N:,} personas, {len(g.unidades)} unidades, "
                     f"{len(g.mu):,} perfiles, IPF {'convergió' if info_ipf['convergio'] else 'NO convergió'} "
                     f"en {info_ipf['iteraciones']} it., {info['segundos']:.0f} s")
    inc = (pd.concat(inconsistencias, ignore_index=True) if inconsistencias else
           pd.DataFrame(columns=["grupo", "bloque", "categoria", "microdato", "publicado", "celdas_enmascaradas"]))
    return Desagregacion(resultados, bloques, inc)


def desagregar_a_disco(microdato: pd.DataFrame, marginales: pd.DataFrame, bloques, grupo: str, unidad: str,
                       directorio, grupos=None, rehacer: bool = False, W: bool = True, personas: bool = True,
                       continuar: bool = True, reportar=print, **opciones) -> pd.DataFrame:
    """Corrida grande (por ejemplo, todas las comunas del país): procesa los grupos de a uno y guarda cada uno en
    `directorio/<grupo>=<clave>/` apenas termina, sin acumular resultados en memoria.

    - Se puede retomar: los grupos ya guardados se saltan (salvo rehacer=True).
    - Se puede repartir: varios procesos con listas `grupos` disjuntas pueden escribir en el mismo directorio.
    - continuar=True: si un grupo falla, se anota en `directorio/errores/<clave>.txt` y se sigue con el resto.
    - opciones: las mismas de desagregar (total, sobrantes, motor_ipf, motor_lp, hilos, partes, ...).
    Devuelve el resumen de los grupos procesados en esta llamada. Se lee con cargar(directorio) o, de a un grupo,
    con corridas(directorio); las distribuciones se generan con `python -m reparto directorio`.
    """
    validar_bloques(bloques, marginales)
    d = Path(directorio)
    d.mkdir(parents=True, exist_ok=True)
    claves = sorted(microdato[grupo].unique()) if grupos is None else list(grupos)
    por_grupo_p = dict(tuple(microdato.groupby(grupo)))
    por_grupo_m = dict(tuple(marginales.groupby(grupo)))
    filas = []
    t0 = time.time()
    for i, clave in enumerate(claves):
        destino = d / f"{grupo}={clave}"
        if (destino / "meta.json").exists() and not rehacer:
            continue
        try:
            if clave not in por_grupo_p:
                raise KeyError(f"el grupo {clave!r} no está en el microdato")
            if clave not in por_grupo_m:
                raise KeyError(f"el grupo {clave!r} no tiene unidades en la tabla de marginales")
            res = desagregar(por_grupo_p[clave], por_grupo_m[clave], bloques, grupo, unidad, grupos=[clave],
                             reportar=None, **opciones)
            tmp = d / f".tmp_{grupo}={clave}"
            shutil.rmtree(tmp, ignore_errors=True)
            res.guardar(tmp, W=W, personas=personas)
            shutil.rmtree(destino, ignore_errors=True)
            tmp.rename(destino)                       # el grupo aparece completo o no aparece
            (d / "errores" / f"{clave}.txt").unlink(missing_ok=True)
            r = res.resumen()
            filas.append(r)
            if reportar:
                f = r.iloc[0]
                reportar(f"[{i + 1}/{len(claves)}] {grupo} {clave}: {f['personas']:,} personas, {f['unidades']} "
                         f"unidades, {f['perfiles']:,} perfiles, {f['segundos']:.0f} s "
                         f"(acumulado {time.time() - t0:.0f} s)")
        except Exception as e:  # noqa: BLE001
            if not continuar:
                raise
            (d / "errores").mkdir(exist_ok=True)
            (d / "errores" / f"{clave}.txt").write_text(traceback.format_exc(), encoding="utf-8")
            if reportar:
                reportar(f"[{i + 1}/{len(claves)}] {grupo} {clave}: ERROR {type(e).__name__}: {e}")
    return pd.concat(filas, ignore_index=True) if filas else pd.DataFrame()
