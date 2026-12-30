"""Distribuciones por unidad (marginales y cruces de 2, 3 o más bloques) a partir de una desagregación.

Uso desde Python:

    res = rp.cargar("resultados/el_tabo")                 # o el resultado de rp.desagregar(...)
    indice = res.distribuciones(ordenes=(1, 2, 3), salida="distribuciones/el_tabo")

Uso desde la terminal (sobre una desagregación guardada con res.guardar):

    python -m reparto resultados/el_tabo --orden 2 3 --salida distribuciones/el_tabo
    python -m reparto resultados/el_tabo --cruce sexo,edad,cine --formato csv
    python -m reparto resultados/el_tabo --orden 2 --bloques sexo edad cine ciuo

Cada cruce se escribe en `salida/orden_k/<bloque1>__<bloque2>__....<formato>` en formato largo
(grupo, unidad, una columna por bloque, conteo), y `salida/indice.csv` lista los archivos generados.

Si `resultados` es una corrida por grupos (desagregar_a_disco: un subdirectorio por comuna), los grupos se leen de a
uno para no cargar el país entero en memoria, y cada cruce queda como una carpeta con un archivo por grupo:
`salida/orden_k/<bloque1>__<bloque2>/<grupo>=<clave>.parquet`. `pd.read_parquet` sobre la carpeta lee el país completo.
"""
import argparse
import itertools
import sys
import time
from math import comb
from pathlib import Path

import pandas as pd


def combinaciones(nombres, ordenes=(2,), bloques=None, cruces=None):
    # Lista de cruces (tuplas de nombres de bloque): todas las combinaciones de `ordenes` bloques entre `bloques`
    # (por defecto, todos), más los cruces explícitos de `cruces`
    usar = list(nombres) if bloques is None else list(bloques)
    faltan = [b for b in usar + [b for c in (cruces or []) for b in c] if b not in nombres]
    if faltan:
        raise KeyError(f"bloques que no existen: {sorted(set(faltan))}; disponibles: {list(nombres)}")
    out = []
    for k in ordenes or ():
        if k < 1 or k > len(usar):
            raise ValueError(f"orden {k} fuera de rango (1 a {len(usar)})")
        out += list(itertools.combinations(usar, k))
    for c in cruces or []:
        c = tuple(c)
        if len(set(c)) != len(c):
            raise ValueError(f"cruce con bloques repetidos: {c}")
        if c not in out:
            out.append(c)
    return out


def distribuciones(res, ordenes=(2,), bloques=None, cruces=None, entero=True, incluir_ceros=False, salida=None,
                   formato="parquet", reportar=None):
    """Calcula los cruces por unidad. Con `salida`, escribe un archivo por cruce y devuelve el índice (DataFrame);
    sin `salida`, devuelve un dict {cruce: DataFrame} (cuidado con la memoria si son muchos).

    ordenes:       tamaños de los cruces (1 = marginales por unidad, 2 = pares, 3 = tríos, ...).
    bloques:       restringe las combinaciones a estos bloques (por defecto, todos).
    cruces:        cruces adicionales explícitos, por ejemplo [("sexo", "edad", "cine")].
    entero:        True usa la tabla redondeada Y; False la fraccional W.
    incluir_ceros: incluye las combinaciones con conteo 0 (de categorías presentes en el grupo).
    formato:       "parquet" o "csv".
    """
    if formato not in ("parquet", "csv"):
        raise ValueError("formato debe ser 'parquet' o 'csv'")
    nombres = [b.nombre for b in res.bloques]
    lista = combinaciones(nombres, ordenes, bloques, cruces)
    if salida is None:
        return {c: res.tabla(list(c), entero, incluir_ceros) for c in lista}
    salida = Path(salida)
    filas = []
    t0 = time.time()
    for i, c in enumerate(lista):
        df = res.tabla(list(c), entero, incluir_ceros)
        rel = Path(f"orden_{len(c)}") / ("__".join(c) + "." + formato)
        (salida / rel.parent).mkdir(parents=True, exist_ok=True)
        if formato == "parquet":
            df.to_parquet(salida / rel, index=False)
        else:
            df.to_csv(salida / rel, index=False)
        filas.append({"orden": len(c), "bloques": " x ".join(c), "archivo": str(rel), "filas": len(df),
                      "total": float(df["conteo"].sum())})
        if reportar and ((i + 1) % 50 == 0 or i + 1 == len(lista)):
            reportar(f"{i + 1}/{len(lista)} cruces ({time.time() - t0:.0f} s)")
    indice = pd.DataFrame(filas)
    indice.to_csv(salida / "indice.csv", index=False)
    return indice


def _escribir(df, ruta, formato):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    if formato == "parquet":
        df.to_parquet(ruta, index=False)
    else:
        df.to_csv(ruta, index=False)


def distribuciones_en_disco(resultados, salida, ordenes=(2,), bloques=None, cruces=None, entero=True,
                            incluir_ceros=False, formato="parquet", reportar=None):
    """Como distribuciones(), pero leyendo una desagregación guardada. Si es una corrida por grupos, procesa los
    grupos de a uno (memoria acotada) y escribe una carpeta por cruce con un archivo por grupo."""
    from .almacen import cargar, corridas
    if formato not in ("parquet", "csv"):
        raise ValueError("formato debe ser 'parquet' o 'csv'")
    subs = corridas(resultados)
    if len(subs) == 1:
        res = cargar(subs[0], W=not entero)
        return distribuciones(res, ordenes, bloques, cruces, entero, incluir_ceros, salida, formato, reportar)
    salida = Path(salida)
    acum, lista, t0 = {}, None, time.time()
    for i, sub in enumerate(subs):
        res = cargar(sub, W=not entero)
        if lista is None:
            lista = combinaciones([b.nombre for b in res.bloques], ordenes, bloques, cruces)
        for c in lista:
            df = res.tabla(list(c), entero, incluir_ceros)
            rel = Path(f"orden_{len(c)}") / "__".join(c)
            _escribir(df, salida / rel / f"{sub.name}.{formato}", formato)
            a = acum.setdefault(c, {"orden": len(c), "bloques": " x ".join(c), "archivo": str(rel), "grupos": 0,
                                    "filas": 0, "total": 0.0})
            a["grupos"] += 1
            a["filas"] += len(df)
            a["total"] += float(df["conteo"].sum())
        if reportar:
            reportar(f"{i + 1}/{len(subs)} grupos ({sub.name}), {len(lista)} cruces ({time.time() - t0:.0f} s)")
    indice = pd.DataFrame(list(acum.values()))
    indice.to_csv(salida / "indice.csv", index=False)
    return indice


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m reparto",
                                 description="Genera cruces por unidad desde una desagregación guardada.")
    ap.add_argument("resultados", help="directorio escrito por Desagregacion.guardar o por desagregar_a_disco")
    ap.add_argument("--orden", type=int, nargs="*", default=None,
                    help="tamaños de los cruces (por ejemplo: --orden 1 2 3). Por defecto 2, salvo que se use --cruce")
    ap.add_argument("--bloques", nargs="+", default=None, help="restringe las combinaciones a estos bloques")
    ap.add_argument("--cruce", action="append", default=[],
                    help="cruce explícito separado por comas (se puede repetir): --cruce sexo,edad,cine")
    ap.add_argument("--salida", default=None, help="directorio de salida (por defecto <resultados>/distribuciones)")
    ap.add_argument("--formato", choices=["parquet", "csv"], default="parquet")
    ap.add_argument("--fraccional", action="store_true", help="usar la tabla fraccional W en vez de la redondeada Y")
    ap.add_argument("--ceros", action="store_true", help="incluir combinaciones con conteo 0")
    ap.add_argument("--listar", action="store_true", help="solo muestra los bloques y cuántos cruces se generarían")
    a = ap.parse_args(argv)

    from .almacen import cargar, corridas
    subs = corridas(a.resultados)
    res = cargar(subs[0], W=False)                # para leer bloques (todas las corridas usan los mismos)
    nombres = [b.nombre for b in res.bloques]
    cruces = [tuple(x.strip() for x in c.split(",") if x.strip()) for c in a.cruce]
    ordenes = a.orden if a.orden is not None else ([] if cruces else [2])
    lista = combinaciones(nombres, ordenes, a.bloques, cruces)
    if a.listar:
        print(f"{len(subs)} corrida(s), {len(nombres)} bloques:")
        for b in res.bloques:
            print(f"  {b.nombre}: {', '.join(map(str, b.nombres_categorias))}")
        k = len(a.bloques or nombres)
        print("cruces posibles por orden: " + ", ".join(f"{o}: {comb(k, o)}" for o in range(1, min(k, 5) + 1)))
        print(f"con estas opciones se generarían {len(lista)} cruces")
        return 0
    salida = a.salida or str(Path(a.resultados) / "distribuciones")
    print(f"{len(subs)} corrida(s), {len(lista)} cruces -> {salida}")
    indice = distribuciones_en_disco(a.resultados, salida, ordenes, a.bloques, cruces, entero=not a.fraccional,
                                     incluir_ceros=a.ceros, formato=a.formato, reportar=print)
    print(f"listo: {len(indice)} cruces, {int(indice['filas'].sum()):,} filas; índice en {salida}/indice.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
