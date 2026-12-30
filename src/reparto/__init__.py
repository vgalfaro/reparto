"""reparto: distribuciones conjuntas a nivel desagregado a partir de microdato agregado y marginales publicados.

    import reparto as rp
    bloques = [rp.Bloque("sexo", variable="sexo", categorias={"n_hombres": [1], "n_mujeres": [2]}), ...]
    res = rp.desagregar(microdato, marginales, bloques, grupo="comuna", unidad="manzana", total="n_per")
    res.cruce("sexo", "edad")      # conteos enteros por unidad
    res.asignar()                  # una unidad para cada persona del microdato
    res.guardar("resultados/x")    # guarda Y, W, perfiles y marginales; se lee con rp.cargar("resultados/x")
    res.distribuciones(ordenes=(2, 3), salida="distribuciones/x")   # todos los cruces de a 2 y de a 3 por unidad
"""
from .almacen import cargar, corridas, guardar
from .datos import consistencia, preparar_grupo
from .distribuciones import distribuciones
from .especificacion import RESTO, Bloque
from .pipeline import desagregar, desagregar_a_disco
from .resultado import Desagregacion, ResultadoGrupo

__version__ = "0.1.0"
__all__ = ["Bloque", "RESTO", "desagregar", "Desagregacion", "ResultadoGrupo", "preparar_grupo", "consistencia",
           "guardar", "cargar", "corridas", "distribuciones",
           "desagregar_a_disco"]
