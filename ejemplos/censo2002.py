"""Ejemplo completo con el Censo 2002 de Chile, que es público con la manzana de cada persona.

Como la ubicación verdadera es conocida, el ejemplo sirve también de validación: se calculan los marginales por
manzana desde el microdato (como los publicaría el instituto), se desagrega y se compara con la tabla verdadera.

Datos: CHL2002.zip de https://github.com/pachadotdev/redatam-microdata (CC BY 4.0), convertido desde REDATAM.

Uso:
    python ejemplos/censo2002.py RUTA/CHL2002.zip --comuna 5605          # El Tabo
    python ejemplos/censo2002.py RUTA/CHL2002.zip --comuna 13108 --hilos 16
La primera vez arma un parquet con las personas (unos 30 s) junto al zip.
"""
import argparse
import io
import os
import time
import zipfile

import numpy as np
import pandas as pd

import reparto as rp

# CIIU Rev.3 a 2 dígitos -> sección (A..Q)
SECCIONES = [("A", [1, 2]), ("B", [5]), ("C", range(10, 15)), ("D", range(15, 38)), ("E", [40, 41]), ("F", [45]),
             ("G", [50, 51, 52]), ("H", [55]), ("I", range(60, 65)), ("J", [65, 66, 67]), ("K", range(70, 75)),
             ("L", [75]), ("M", [80]), ("N", [85]), ("O", range(90, 94)), ("P", [95]), ("Q", [99])]
EDAD = [("0_5", 0, 5), ("6_13", 6, 13), ("14_17", 14, 17), ("18_24", 18, 24), ("25_44", 25, 44), ("45_59", 45, 59),
        ("60_mas", 60, 130)]

# 18 bloques: los de la base por manzana del Censo 2024 que tienen un análogo en 2002
BLOQUES = [
    rp.Bloque("edad", variable="edad", categorias={f"n_edad_{n}": range(lo, hi + 1) for n, lo, hi in EDAD}),
    rp.Bloque("sexo", variable="sexo", categorias={"n_hombres": [1], "n_mujeres": [2]}),
    rp.Bloque("inmigrante", variable="lugnac", categorias={"n_inmigrantes": [3]}),
    rp.Bloque("pueblo", variable="cultura", categorias={"n_pueblos_orig": range(1, 9)}),
    rp.Bloque("religion", variable="religion", categorias={"n_religion": range(1, 9)}),
    *[rp.Bloque(f"dis_{k}", variable=k, categorias={f"n_{k}": [1]})
      for k in ["ceguera", "sordera", "mudez", "lisiado", "dmental"]],
    rp.Bloque("discapacidad", variable="resdiscap", categorias={"n_discapacidad": range(1, 10)}),
    rp.Bloque("estado_civil", variable="ecivil", categorias={
        "n_casado": [1], "n_conviviente": [2], "n_anulado_separado": [4, 5], "n_viudo": [6], "n_soltero": [3]}),
    rp.Bloque("cine", variable="tipoer", categorias={
        "n_cine_nunca_prebasica": [1, 2], "n_cine_primaria": [4], "n_cine_secundaria": [5, 6, 7, 8, 9, 10, 12],
        "n_cine_terciaria": [11, 13, 14, 15], "n_cine_especial": [3]}),
    rp.Bloque("analfabetismo", categorias={"n_analfabet": lambda d: (d["edad"] >= 15) & (d["lee"] == 2)}),
    rp.Bloque("fuerza_trabajo", variable="slaboral", categorias={
        "n_ocupado": [1, 2, 4], "n_desocupado": [3, 5], "n_fuera_fuerza_trabajo": [6, 7, 8, 9, 10]}),
    rp.Bloque("cise", variable="trabaja", categorias={
        "n_cise_independientes": [3, 4], "n_cise_dependientes": [1, 2], "n_cise_no_remunerado": [5]}),
    rp.Bloque("ciuo", variable="ciuo1", categorias={f"n_ciuo_{k}": [k] for k in range(10)}),
    rp.Bloque("caenes", variable="ciiu_seccion", categorias={f"n_caenes_{s}": [s] for s, _ in SECCIONES}),
]


def _leer(z, nombre, cols):
    with z.open(nombre) as f:
        return pd.read_csv(io.TextIOWrapper(f, encoding="latin1"), sep=";", usecols=cols)


def personas(ruta_zip):
    # Una fila por persona con su manzana (MANZENT) y comuna, y las variables que usan los bloques
    ruta = os.path.splitext(ruta_zip)[0] + "_personas.parquet"
    if os.path.exists(ruta):
        return pd.read_parquet(ruta)
    vars_p = ["PERSONA_REF_ID", "HOGAR_REF_ID", "SEXO", "EDAD", "CULTURA", "LUGNAC", "RELIGION", "CEGUERA", "SORDERA",
              "MUDEZ", "LISIADO", "DMENTAL", "RESDISCAP", "ECIVIL", "TIPOER", "LEE", "SLABORAL", "TRABAJA", "OCUPACIO",
              "GIRO"]
    with zipfile.ZipFile(ruta_zip) as z:
        per = _leer(z, "PERSONA.csv", vars_p)
        hog = _leer(z, "HOGAR.csv", ["HOGAR_REF_ID", "VIVIENDA_REF_ID"])
        viv = _leer(z, "VIVIENDA.csv", ["VIVIENDA_REF_ID", "SECTOR_REF_ID"])
        sec = _leer(z, "SECTOR.csv", ["SECTOR_REF_ID", "MANZENT_REF_ID"])
        man = _leer(z, "MANZENT.csv", ["MANZENT_REF_ID", "ZONALOC_REF_ID"])
        zon = _leer(z, "ZONALOC.csv", ["ZONALOC_REF_ID", "AREA_REF_ID"])
        are = _leer(z, "AREA.csv", ["AREA_REF_ID", "DISTRITO_REF_ID"])
        dis = _leer(z, "DISTRITO.csv", ["DISTRITO_REF_ID", "COMUNA_REF_ID"])
        com = _leer(z, "COMUNA.csv", ["COMUNA_REF_ID", "COMUNA"])
    geo = (sec.merge(man, on="MANZENT_REF_ID").merge(zon, on="ZONALOC_REF_ID").merge(are, on="AREA_REF_ID")
           .merge(dis, on="DISTRITO_REF_ID").merge(com, on="COMUNA_REF_ID"))
    hog = hog.merge(viv, on="VIVIENDA_REF_ID").merge(geo[["SECTOR_REF_ID", "MANZENT_REF_ID", "COMUNA"]],
                                                    on="SECTOR_REF_ID")
    per = per.merge(hog[["HOGAR_REF_ID", "MANZENT_REF_ID", "COMUNA"]], on="HOGAR_REF_ID")
    ciuo = per["OCUPACIO"].where(per["OCUPACIO"].between(1, 93))
    seccion = pd.Series(pd.NA, index=per.index, dtype="object")
    for s, cods in SECCIONES:
        seccion[per["GIRO"].isin(list(cods))] = s
    out = pd.DataFrame({
        "persona": per["PERSONA_REF_ID"], "manzana": per["MANZENT_REF_ID"], "comuna": per["COMUNA"],
        "edad": per["EDAD"].where(per["EDAD"] <= 108), "sexo": per["SEXO"], "lugnac": per["LUGNAC"],
        "cultura": per["CULTURA"], "religion": per["RELIGION"],
        **{k: per[k.upper()] for k in ["ceguera", "sordera", "mudez", "lisiado", "dmental", "resdiscap", "ecivil",
                                       "tipoer", "slaboral", "trabaja"]},
        "lee": per["LEE"], "ciuo1": pd.array(np.where(ciuo == 1, 0, ciuo // 10), dtype="Int64"),
        "ciiu_seccion": seccion})
    out.to_parquet(ruta, index=False)
    return out


def marginales(per, bloques):
    # Lo que publicaría el instituto: por manzana, el total y el conteo de cada categoría de cada bloque
    cols = {"comuna": per.groupby("manzana")["comuna"].first(), "n": per.groupby("manzana").size()}
    for b in bloques:
        cod = pd.Series(b.codigos(per), index=per.index)
        for c, col in enumerate(b.columnas):
            cols[col] = (cod == c).groupby(per["manzana"]).sum()
    return pd.DataFrame(cols).reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zip")
    ap.add_argument("--comuna", type=int, default=5605)
    ap.add_argument("--hilos", type=int, default=0)
    ap.add_argument("--motor-lp", default="highs")
    ap.add_argument("--motor-ipf", default="cpu")
    ap.add_argument("--guardar", default=None, help="directorio donde guardar la desagregación (Y, W, perfiles)")
    ap.add_argument("--pais", action="store_true",
                    help="todas las comunas, una carpeta por comuna en --guardar (se puede retomar)")
    ap.add_argument("--parte", default="1/1",
                    help="con --pais, i/n: procesa solo la parte i de n (para repartir entre procesos o nodos)")
    a = ap.parse_args()
    per = personas(a.zip)
    if a.pais:
        if not a.guardar:
            ap.error("--pais requiere --guardar")
        i, n = map(int, a.parte.split("/"))
        comunas = sorted(per["comuna"].unique())
        # reparto alternado para equilibrar tamaños entre partes
        mias = [c for c, _ in sorted(per["comuna"].value_counts().items(), key=lambda x: -x[1])][i - 1::n]
        print(f"país: {len(per):,} personas, {len(comunas)} comunas; parte {i}/{n}: {len(mias)} comunas")
        marg = marginales(per, BLOQUES)
        rp.desagregar_a_disco(per, marg, BLOQUES, grupo="comuna", unidad="manzana", directorio=a.guardar,
                              grupos=sorted(mias), total="n", hilos=a.hilos, motor_lp=a.motor_lp,
                              motor_ipf=a.motor_ipf)
        print(f"cruces con: python -m reparto {a.guardar} --orden 2 3")
        return
    per = per[per["comuna"] == a.comuna].reset_index(drop=True)
    marg = marginales(per, BLOQUES)
    print(f"comuna {a.comuna}: {len(per):,} personas, {len(marg)} manzanas, {len(BLOQUES)} bloques, "
          f"{sum(len(b.columnas) for b in BLOQUES)} columnas de marginales")
    t0 = time.time()
    res = rp.desagregar(per, marg, BLOQUES, grupo="comuna", unidad="manzana", total="n", hilos=a.hilos,
                        motor_lp=a.motor_lp, motor_ipf=a.motor_ipf, reportar=print)
    print(f"listo en {time.time() - t0:.0f} s")
    if a.guardar:
        res.guardar(a.guardar)
        print(f"guardado en {a.guardar}; cruces con: python -m reparto {a.guardar} --orden 2 3")
    print(res.resumen().to_string(index=False))
    diag = res.diagnostico()
    print(diag.pivot_table(index="restriccion", columns="tabla", values=["max", "medio"]).round(2).to_string())

    # Validación contra la verdad: un cruce de dos bloques por manzana, unidades mal ubicadas en su interior
    r = res[a.comuna]
    for b1, b2 in [("sexo", "fuerza_trabajo"), ("edad", "cine"), ("cine", "ciuo")]:
        cod = {b.nombre: b for b in BLOQUES}
        verdad = (pd.DataFrame({"unidad": per["manzana"],
                                b1: np.array(cod[b1].nombres_categorias, dtype=object)[cod[b1].codigos(per)],
                                b2: np.array(cod[b2].nombres_categorias, dtype=object)[cod[b2].codigos(per)]})
                  .value_counts().rename("verdad").reset_index())
        err = {}
        for nombre, entero in (("W", False), ("Y", True)):
            m = r.cruce(b1, b2, entero).merge(verdad, on=["unidad", b1, b2], how="outer").fillna(0)
            err[nombre] = 100 * (m["conteo"] - m["verdad"]).abs().sum() / (2 * len(per))
        print(f"cruce {b1} x {b2}: personas mal ubicadas en el interior del cruce: W {err['W']:.1f} %, "
              f"Y {err['Y']:.1f} %")


if __name__ == "__main__":
    main()
