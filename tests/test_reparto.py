"""Tests con datos sintéticos: se generan personas con unidad conocida, se calculan sus marginales y se verifica que el
pipeline cumpla las restricciones. Correr con `pytest` o `python tests/test_reparto.py`."""
import numpy as np
import pandas as pd
try:
    import pytest
except ImportError:                       # permite correr el archivo sin pytest
    import contextlib
    import re
    import warnings

    class pytest:  # noqa: N801
        @staticmethod
        @contextlib.contextmanager
        def raises(tipo, match=None):
            try:
                yield
            except tipo as e:
                assert match is None or re.search(match, str(e)), str(e)
                return
            raise AssertionError(f"no se lanzó {tipo.__name__}")

        @staticmethod
        @contextlib.contextmanager
        def warns(tipo, match=None):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                yield
            assert any(issubclass(x.category, tipo) and (match is None or re.search(match, str(x.message)))
                       for x in w), "no se emitió la advertencia"

import reparto as rp

BLOQUES = [
    rp.Bloque("sexo", variable="sexo", categorias={"n_hombres": [1], "n_mujeres": [2]}),
    rp.Bloque("edad", variable="edad", categorias={"n_0_14": range(0, 15), "n_15_64": range(15, 65),
                                                   "n_65_mas": range(65, 120)}),
    rp.Bloque("actividad", categorias={"n_ocupados": lambda d: (d["edad"] >= 15) & (d["act"] == 1),
                                       "n_desocupados": lambda d: (d["edad"] >= 15) & (d["act"] == 2)}),
    rp.Bloque("inmigrante", variable="nac", categorias={"n_inmigrantes": [2]}),
]


def sinteticos(semilla=0, grupos=("A", "B"), unidades=20):
    rng = np.random.default_rng(semilla)
    filas = []
    for g in grupos:
        tam = rng.integers(1, 120, unidades)
        for u, k in enumerate(tam):
            sesgo = rng.uniform(0.6, 1.4)
            edad = np.clip(rng.normal(35 * sesgo, 20, k), 0, 100).astype(int)
            filas.append(pd.DataFrame({
                "grupo": g, "unidad_verdadera": f"{g}{u:03d}", "sexo": rng.integers(1, 3, k), "edad": edad,
                "act": rng.choice([1, 2, 3, 9], k, p=[0.5 * sesgo / 1.4, 0.05, 0.4, 0.05 + 0.5 * (1 - sesgo / 1.4)]),
                "nac": rng.choice([1, 2], k, p=[0.9, 0.1])}))
    micro = pd.concat(filas, ignore_index=True)
    marg = []
    for (g, u), d in micro.groupby(["grupo", "unidad_verdadera"]):
        fila = {"grupo": g, "unidad": u, "n": len(d)}
        for b in BLOQUES:
            cod = b.codigos(d)
            for c, col in enumerate(b.columnas):
                fila[col] = int((cod == c).sum())
        marg.append(fila)
    return micro, pd.DataFrame(marg)


def test_restricciones():
    micro, marg = sinteticos()
    res = rp.desagregar(micro, marg, BLOQUES, grupo="grupo", unidad="unidad")
    assert len(res.inconsistencias) == 0
    for r in res:
        assert r.info["ipf"]["convergio"]
        assert r.info["redondeo"]["perfiles_exactos"]
        assert r.info["redondeo"]["cumple_cota"]
        assert (r.Y >= 0).all()
        diag = r.diagnostico()
        w = diag[diag["tabla"] == "W"]
        assert (w["max"] <= 0.1 + 1e-4 * 120).all(), w
        y = diag[diag["tabla"] == "Y"]
        assert y.loc[y["restriccion"] == "perfiles", "max"].iloc[0] == 0
        assert (y["max"] <= r.info["redondeo"]["cota"] + 0.2).all(), y


def test_cruce_y_tabla():
    micro, marg = sinteticos(1, grupos=("A",))
    res = rp.desagregar(micro, marg, BLOQUES, grupo="grupo", unidad="unidad")
    cr = res.cruce("sexo", "edad")
    assert set(cr.columns) == {"grupo", "unidad", "sexo", "edad", "conteo"}
    assert cr["conteo"].sum() == len(micro)
    assert set(cr["edad"]) <= {"n_0_14", "n_15_64", "n_65_mas", rp.RESTO}
    # sumar el cruce sobre edad da los hombres por unidad, cerca de lo publicado
    h = cr[cr["sexo"] == "n_hombres"].groupby("unidad")["conteo"].sum()
    pub = marg.set_index("unidad")["n_hombres"]
    assert (h.reindex(pub.index, fill_value=0) - pub).abs().max() <= res["A"].info["redondeo"]["cota"]
    frac = res.cruce("sexo", "edad", entero=False)
    assert abs(frac["conteo"].sum() - len(micro)) < 1e-6


def test_asignar():
    micro, marg = sinteticos(2, grupos=("A",))
    res = rp.desagregar(micro, marg, BLOQUES, grupo="grupo", unidad="unidad")
    asig = res.asignar(semilla=3)
    assert asig.index.equals(micro.index) or set(asig.index) == set(micro.index)
    assert asig.notna().all()
    r = res["A"]
    cont = pd.crosstab(r.grupo.perfil_de_persona, asig.loc[r.grupo.indice].to_numpy())
    Y = pd.DataFrame(r.Y, columns=r.grupo.unidades).loc[:, cont.columns]
    assert (cont.to_numpy() == Y.to_numpy()[cont.index]).all()


def test_enmascarados():
    micro, marg = sinteticos(3, grupos=("A",))
    marg = marg.astype({"n_inmigrantes": float})
    marg.loc[marg["n_inmigrantes"].between(1, 3), "n_inmigrantes"] = np.nan
    res = rp.desagregar(micro, marg, BLOQUES, grupo="grupo", unidad="unidad")
    r = res["A"]
    assert r.info["ipf"]["convergio"] and r.info["redondeo"]["perfiles_exactos"]
    nu = r.grupo.nus[3]
    assert np.isnan(nu[-1]).sum() == np.isnan(nu[0]).sum() > 0       # el resto también queda libre


def test_sobrantes():
    micro, marg = sinteticos(4, grupos=("A",))
    quitada = marg.iloc[[0]]
    marg2 = marg.drop(index=quitada.index)
    with pytest.raises(ValueError, match="sobrantes"):
        rp.desagregar(micro, marg2, BLOQUES, grupo="grupo", unidad="unidad")
    res = rp.desagregar(micro, marg2, BLOQUES, grupo="grupo", unidad="unidad", sobrantes="contenedor")
    r = res["A"]
    assert r.grupo.unidades[-1] == "__sin_unidad__"
    assert r.Y[:, -1].sum() == int(quitada["n"].iloc[0]) or abs(r.Y[:, -1].sum() - quitada["n"].iloc[0]) <= \
        r.info["redondeo"]["cota"]


def test_inconsistencia_y_validacion():
    micro, marg = sinteticos(5, grupos=("A",))
    marg.loc[0, "n_hombres"] += 1
    marg.loc[0, "n_mujeres"] -= 1
    with pytest.warns(UserWarning, match="no coinciden"):
        res = rp.desagregar(micro, marg, BLOQUES, grupo="grupo", unidad="unidad", max_iter=200, redondeo=False)
    assert set(res.inconsistencias["categoria"]) == {"n_hombres", "n_mujeres"}
    marg.loc[0, "n_hombres"] += 5
    with pytest.raises(ValueError, match="suman más que el total"):
        rp.desagregar(micro, marg, BLOQUES, grupo="grupo", unidad="unidad")
    with pytest.raises(ValueError, match="excluyentes"):
        malo = [rp.Bloque("x", variable="edad", categorias={"n_0_14": range(0, 20), "n_15_64": range(15, 65)})]
        rp.desagregar(micro, marg, malo, grupo="grupo", unidad="unidad")


def test_guardar_y_cargar():
    import tempfile
    micro, marg = sinteticos(6, grupos=("A", "B"))
    marg2 = marg.drop(index=marg.index[0])                         # grupo A con contenedor
    res = rp.desagregar(micro, marg2, BLOQUES, grupo="grupo", unidad="unidad", sobrantes="contenedor")
    with tempfile.TemporaryDirectory() as d:
        res.guardar(d)
        res2 = rp.cargar(d)
        assert len(res2) == len(res)
        for clave in ("A", "B"):
            r, r2 = res[clave], res2[clave]
            assert (r.Y == r2.Y).all() and np.allclose(r.W, r2.W, atol=1e-9)
            assert list(r.grupo.unidades) == list(r2.grupo.unidades)
            pd.testing.assert_frame_equal(r.diagnostico(), r2.diagnostico())
            pd.testing.assert_series_equal(r.asignar(1), r2.asignar(1), check_index_type=False)
        a = res.tabla(["sexo", "actividad"]).sort_values(["grupo", "unidad", "sexo", "actividad"])
        b = res2.tabla(["sexo", "actividad"]).sort_values(["grupo", "unidad", "sexo", "actividad"])
        assert (a.to_numpy() == b.to_numpy()).all()
        # sin W ni personas
        d2 = d + "/liviano"
        res.guardar(d2, W=False, personas=False)
        res3 = rp.cargar(d2)
        assert (res3["B"].Y == res["B"].Y).all() and res3["B"].W is None
        with pytest.raises(ValueError, match="microdato"):
            res3.asignar()


def test_distribuciones():
    import tempfile
    from reparto.distribuciones import main
    micro, marg = sinteticos(7, grupos=("A", "B"))
    res = rp.desagregar(micro, marg, BLOQUES, grupo="grupo", unidad="unidad")
    with tempfile.TemporaryDirectory() as d:
        res.guardar(d + "/res")
        assert main([d + "/res", "--orden", "1", "2", "3", "--cruce", "sexo,edad,actividad,inmigrante"]) == 0
        ind = pd.read_csv(d + "/res/distribuciones/indice.csv")
        assert list(ind.groupby("orden").size()) == [4, 6, 4, 1]
        assert (ind["total"] == len(micro)).all()
        # coherencia: sumar el cruce de 3 sobre un bloque da el cruce de 2
        t3 = pd.read_parquet(d + "/res/distribuciones/orden_3/sexo__edad__actividad.parquet")
        t2 = pd.read_parquet(d + "/res/distribuciones/orden_2/sexo__edad.parquet")
        s = t3.groupby(["grupo", "unidad", "sexo", "edad"], observed=True)["conteo"].sum()
        assert (s.sort_index() == t2.set_index(["grupo", "unidad", "sexo", "edad"])["conteo"].sort_index()).all()
        assert main([d + "/res", "--cruce", "sexo,edad", "--formato", "csv", "--salida", d + "/csv"]) == 0
        assert len(pd.read_csv(d + "/csv/orden_2/sexo__edad.csv")) == len(t2)
    out = res.distribuciones(ordenes=(2,), bloques=["sexo", "edad"])
    assert list(out) == [("sexo", "edad")]
    with pytest.raises(KeyError, match="no existen"):
        res.distribuciones(bloques=["sexo", "xx"])


def test_corrida_por_grupos():
    import os
    import tempfile
    from reparto.distribuciones import main
    micro, marg = sinteticos(8, grupos=("A", "B", "C"))
    marg_mal = marg[marg["grupo"] != "C"]                          # C no tiene marginales: debe fallar solo C
    with tempfile.TemporaryDirectory() as d:
        r1 = rp.desagregar_a_disco(micro, marg_mal, BLOQUES, "grupo", "unidad", d, reportar=None)
        assert list(r1["grupo"]) == ["A", "B"]
        assert os.path.exists(f"{d}/errores/C.txt")
        # retomar: A y B se saltan, C ahora sí corre
        r2 = rp.desagregar_a_disco(micro, marg, BLOQUES, "grupo", "unidad", d, reportar=None)
        assert list(r2["grupo"]) == ["C"] and not os.path.exists(f"{d}/errores/C.txt")
        assert [p.name for p in rp.corridas(d)] == ["grupo=A", "grupo=B", "grupo=C"]
        res = rp.cargar(d)
        assert len(res) == 3
        directo = rp.desagregar(micro, marg, BLOQUES, grupo="grupo", unidad="unidad")
        for k in ("A", "B", "C"):
            assert (res[k].Y == directo[k].Y).all()               # mismo resultado que en una sola corrida
        assert main([d, "--orden", "2"]) == 0
        ind = pd.read_csv(f"{d}/distribuciones/indice.csv")
        assert len(ind) == 6 and (ind["grupos"] == 3).all() and (ind["total"] == len(micro)).all()
        pais = pd.read_parquet(f"{d}/distribuciones/orden_2/sexo__edad")
        ref = res.cruce("sexo", "edad")
        assert len(pais) == len(ref) and pais["conteo"].sum() == ref["conteo"].sum()


if __name__ == "__main__":
    import sys
    fallas = 0
    for nombre, f in list(globals().items()):
        if nombre.startswith("test_"):
            try:
                f()
                print(f"ok    {nombre}")
            except Exception as e:  # noqa: BLE001
                fallas += 1
                print(f"FALLA {nombre}: {type(e).__name__}: {e}")
    sys.exit(1 if fallas else 0)
