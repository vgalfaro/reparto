# reparto

Estima la distribución conjunta de varias variables **a un nivel más desagregado que el publicado** (por ejemplo, por
manzana), a partir de:

1. un **microdato** con una fila por persona y una ubicación gruesa (por ejemplo, la comuna), y
2. una tabla de **marginales** por unidad fina (por ejemplo, por manzana), con un conteo por categoría de cada variable,
   una variable a la vez.

El resultado es, para cada unidad fina, cuántas personas hay con cada combinación de categorías. Se entrega como tabla
fraccional (valores esperados) y como tabla entera que respeta lo publicado con desviación acotada. Además, se puede
asignar una unidad fina a cada persona del microdato.

## Método

Las personas se agrupan en **perfiles**: combinaciones de categorías de todas las variables (bloques) que aparecen en el
microdato del grupo. El problema es estimar `W[p, m]`, las personas del perfil `p` en la unidad `m`.

**1. Ajuste (IPF / raking).** Se busca `W >= 0` que cumpla:

- `sum_m W[p, m] = mu_p`: cada perfil tiene en el grupo tantas personas como en el microdato.
- `sum_p W[p, m] = n_m`: total publicado de cada unidad.
- Para cada bloque, categoría y unidad, la suma de los perfiles de esa categoría es igual al conteo publicado.

Partiendo de una semilla uniforme, el IPF converge a la tabla de **máxima entropía** que cumple las restricciones
(Deming y Stephan, 1940; Csiszár, 1975). La categoría implícita **resto** (personas que no caen en ninguna categoría
publicada) se calcula sola. Los conteos enmascarados (NaN) quedan sin restricción.

**2. Redondeo controlado.** `W` casi nunca es entera. El paquete calcula una tabla entera `Y` con el **Algoritmo 1 de
Cembrano, Correa y Verdugo (2022)**, que extiende el redondeo iterativo de Beck y Fiala (1981):

1. Se toma un vértice del politopo `{0 <= x <= 1, A x = A x0}`, con `x0` la parte fraccional de `W`.
2. Se fijan iterativamente las celdas que quedan enteras.

Garantías:

- Cada perfil conserva **exactamente** su número de personas.
- Los totales por unidad y cada conteo de bloque se desvían de `W` a lo más `2d - 4`, con `d = 2 + número de bloques`.
  En la práctica la desviación es de pocas personas.

Los programas lineales se resuelven con **HiGHS**, incluido en scipy. Si hay licencia, se puede usar **Gurobi**, que es
más rápido.

## Instalación

```bash
pip install -e .            # numpy, pandas, scipy, pyarrow
pip install -e .[gpu]       # opcional: IPF en GPU (cupy)
pip install -e .[gurobi]    # opcional: Gurobi para los LP
```

## Uso

```python
import reparto as rp

bloques = [
    rp.Bloque("sexo", variable="sexo", categorias={"n_hombres": [1], "n_mujeres": [2]}),
    rp.Bloque("edad", variable="edad",
              categorias={"n_0_14": range(0, 15), "n_15_64": range(15, 65), "n_65_mas": range(65, 130)}),
    # una categoría puede depender de varias variables
    rp.Bloque("analfabetismo", categorias={"n_analfabet": lambda d: (d["edad"] >= 15) & (d["lee"] == 2)}),
]

res = rp.desagregar(
    microdato,              # una fila por persona: columna "comuna" + variables de los bloques
    marginales,             # una fila por manzana: "comuna", "manzana", "n" + columnas n_hombres, n_mujeres, ...
    bloques,
    grupo="comuna",         # unidad donde se conoce la conjunta (el microdato)
    unidad="manzana",       # unidad desagregada (columnas de los marginales)
    total="n",
)

res.resumen()                        # convergencia y garantías por grupo
res.diagnostico()                    # desviación frente a lo publicado, por restricción
res.inconsistencias                  # categorías donde microdato y marginales no cuadran
res.cruce("sexo", "edad")            # conteos enteros por manzana, formato largo
res.tabla(["sexo", "edad", "analfabetismo"])   # cualquier combinación de bloques
res.cruce("sexo", "edad", entero=False)        # valores esperados (W)
res.asignar(semilla=0)               # una manzana para cada persona del microdato
res[13108].W, res[13108].Y       # matrices perfil x unidad de un grupo
res.guardar("resultados/censo")      # guarda W, Y redondeada, perfiles y marginales
```

### Guardar la tabla redondeada y generar distribuciones

El IPF y el redondeo se corren una vez. `res.guardar(directorio)` deja todo en disco y `rp.cargar(directorio)` lo
vuelve a leer, sin el microdato ni volver a estimar:

| Archivo | Contenido |
|---|---|
| `Y.parquet` | matriz redondeada en formato largo: `grupo, perfil, unidad, conteo` (solo conteos > 0) |
| `perfiles.parquet` | `grupo, perfil`, la categoría de cada bloque y `mu` (personas del perfil) |
| `W.parquet` | matriz fraccional del IPF: `grupo, perfil, unidad, valor` (se omite con `W=False`) |
| `unidades.parquet` | total y marginales publicados por unidad (NaN = enmascarado) |
| `personas.parquet` | fila del microdato y su perfil, para `asignar()` (se omite con `personas=False`) |
| `meta.json`, `inconsistencias.csv` | bloques, categorías, grupos, convergencia y garantías de cada corrida |

`Y.parquet` unido con `perfiles.parquet` por `grupo, perfil` es la tabla completa: cualquier cruce por unidad es una
suma de `conteo` agrupando por unidad y las columnas de los bloques, también fuera de Python.

Para generar las distribuciones por unidad (marginales, cruces de a 2, de a 3, ...) hay un comando:

```bash
# todos los cruces de a 2 y de a 3 entre todos los bloques
python -m reparto resultados/censo --orden 2 3
# solo entre algunos bloques, en CSV
python -m reparto resultados/censo --orden 2 --bloques sexo edad cine ciuo --formato csv
# cruces puntuales (se puede repetir --cruce)
python -m reparto resultados/censo --cruce sexo,edad,cine --cruce cine,ciuo
# ver bloques y cuántos cruces se generarían
python -m reparto resultados/censo --orden 3 --listar
```

Cada cruce queda en `<salida>/orden_k/<bloque1>__<bloque2>__....parquet` en formato largo (`grupo, unidad`, una
columna por bloque, `conteo`), y `<salida>/indice.csv` lista los archivos con su número de filas y total. Por defecto
la salida es `<resultados>/distribuciones` y se usa la tabla entera `Y`. `--fraccional` usa `W` y `--ceros` incluye
las combinaciones con conteo 0. Instalado con pip, el mismo comando está como `reparto-distribuciones`. Desde
Python: `res.distribuciones(ordenes=(2, 3), salida="...")`.

Todos los cruces salen de la misma tabla `Y`, así que son coherentes entre sí: sumar un cruce de 3 sobre uno de sus
bloques da exactamente el cruce de 2 correspondiente, y todos suman el total de personas. Con 18 bloques hay 153
cruces de a 2 y 816 de a 3; con 27, 351 y 2.925.

### Datos de entrada

- **Microdato.** Cada fila es una persona. Debe tener la columna de grupo y las variables que usan los bloques.
- **Marginales.**
  - Cada fila es una unidad, con la columna de grupo, el identificador de unidad y el total de personas.
  - Además, una columna por categoría publicada de cada bloque. No hace falta publicar todas las categorías: lo que no
    está va al resto.
  - Un conteo enmascarado se deja como NaN.
- **Sobrantes.** Si en un grupo el microdato tiene más personas que la suma de los totales publicados (por ejemplo,
  personas sin manzana asignada), `sobrantes="contenedor"` agrega una unidad sin marginales que las recibe. Con el valor
  por defecto se lanza un error.
- **Consistencia.** Si un total por categoría del grupo no coincide entre microdato y marginales, el ajuste no puede
  cumplir todo. El paquete avisa y lo detalla en `res.inconsistencias`.

### Opciones

| Parámetro | Por defecto | Para qué |
|---|---|---|
| `redondeo` | `True` | calcular además la tabla entera `Y` |
| `motor_ipf` | `"cpu"` | `"gpu"` para grupos grandes (requiere cupy) |
| `motor_lp` | `"highs"` | `"gurobi"` si hay licencia |
| `tol`, `tol_rel` | `0.1`, `1e-4` | convergencia del IPF: error ≤ max(tol, tol_rel × tamaño) |
| `partes` | `1` | > 1 divide los perfiles para redondear grupos muy grandes |
| `grupos` | todos | procesar solo algunos grupos |
| `reportar` | `None` | función para mensajes de avance, por ejemplo `print` |

### Escala y tiempos

El costo crece con perfiles × unidades por grupo. Referencia: El Tabo, Censo 2002 (7.028 personas, 445 manzanas,
2.131 perfiles, 18 bloques) toma 14 s de IPF en CPU y 8 min de redondeo con HiGHS.

- El redondeo domina el tiempo. Gurobi lo acelera bastante en grupos grandes.
- Para comunas de cientos de miles de habitantes conviene `motor_ipf="gpu"`, `motor_lp="gurobi"` y, si el LP no cabe
  en memoria, `partes > 1`.
- Si solo se necesitan valores esperados, `redondeo=False` entrega `W` en segundos.

## Nivel país

`desagregar(...)` procesa todos los grupos del microdato (con `grupos=None`, todas las comunas) y devuelve un solo
`res` en memoria. Sirve para una comuna o una región chica. Para el país completo conviene `desagregar_a_disco`, que
procesa las comunas de a una y guarda cada una apenas termina:

```python
rp.desagregar_a_disco(microdato, marginales, bloques, grupo="comuna", unidad="manzana", total="n",
                      directorio="resultados/pais", motor_lp="gurobi", motor_ipf="gpu")
```

- **Una carpeta por comuna:** `resultados/pais/comuna=13101/`, con el mismo formato de `res.guardar`. La carpeta
  aparece solo cuando la comuna terminó completa.
- **Se puede retomar:** si la corrida se corta, al volver a llamarla se saltan las comunas ya guardadas
  (`rehacer=True` las recalcula).
- **Se puede repartir:** varios procesos o nodos pueden escribir en el mismo directorio con listas `grupos`
  disjuntas.
- **Errores:** si una comuna falla, se anota en `resultados/pais/errores/<comuna>.txt` y la corrida sigue
  (`continuar=False` detiene todo).

Después, las distribuciones se generan con el mismo comando. Lee las comunas de a una, así que la memoria no crece
con el país:

```bash
python -m reparto resultados/pais --orden 2 3
```

Cada cruce queda como una carpeta con un archivo por comuna (`orden_2/sexo__edad/comuna=13101.parquet`, ...).
`pd.read_parquet("resultados/pais/distribuciones/orden_2/sexo__edad")` lee el país entero. `rp.cargar("resultados/pais")`
junta todas las comunas en un solo `res`, pero eso sí carga todo en memoria; para recorrerlas de a una está
`rp.corridas("resultados/pais")`.

**Costo.** Las matrices W e Y son densas (perfiles × unidades) por comuna. En las comunas más grandes del Censo 2024
eso son cientos de miles de perfiles por miles de manzanas, varios GB por comuna, y con HiGHS el redondeo puede tardar
horas o días. Para esas comunas conviene `motor_ipf="gpu"`, `motor_lp="gurobi"` con `hilos`, y `partes > 1`, y
correrlas en nodos aparte de las comunas chicas.

El ejemplo del 2002 trae este modo, y `--parte i/n` reparte las comunas entre procesos:

```bash
python ejemplos/censo2002.py CHL2002.zip --pais --guardar resultados/pais2002 --parte 1/4   # y 2/4, 3/4, 4/4
```

## Ejemplo con datos reales: Censo 2002 de Chile

El microdato del Censo 2002 es público con la manzana de cada persona
([redatam-microdata](https://github.com/pachadotdev/redatam-microdata), CC BY 4.0). El ejemplo:

1. calcula los marginales por manzana como los publicaría el instituto;
2. desagrega con 18 bloques (los de la base por manzana de 2024 que existen en 2002);
3. compara con la verdad.

```bash
python ejemplos/censo2002.py RUTA/CHL2002.zip --comuna 5605      # El Tabo
```

Resultado en El Tabo:

- `Y` conserva exactamente los perfiles y se aleja a lo más 9 personas de los conteos publicados (0,3–1,1 en promedio,
  según la restricción; la cota teórica es 36).
- Contra la manzana verdadera, el interior de los cruces queda con estas personas mal ubicadas:

| Cruce | `W` | `Y` |
|---|---|---|
| sexo × fuerza de trabajo | 8,3 % | 11,7 % |
| edad × educación (CINE) | 13,5 % | 16,6 % |
| educación × ocupación (CIUO) | 8,9 % | 13,0 % |

El redondeo agrega 3–4 puntos: es el costo de tener conteos enteros.

## Tests

```bash
pytest tests/          # o, sin pytest: python tests/test_reparto.py
```

Los tests generan datos sintéticos con ubicación conocida y verifican:

- que el IPF cumpla los marginales y el redondeo sus garantías;
- los cruces, la asignación persona → unidad, los conteos enmascarados y los sobrantes;
- guardar y cargar (W, Y, diagnóstico y asignación idénticos) y la coherencia entre cruces de distinto orden;
- la corrida por grupos: retomar, errores por grupo y el mismo resultado que una corrida única;
- los errores de especificación.

## Privacidad

Si los marginales de entrada son públicos, todo lo que calcula el paquete es post-procesamiento de datos públicos. Pero
los marginales exactos por unidad chica permiten por sí solos ataques de reidentificación. Si quien corre el paquete es
el instituto con datos internos, conviene agregar ruido (privacidad diferencial) a los marginales **antes** de
desagregar: todo lo posterior hereda la garantía.

## Referencias

- Beck, J. y Fiala, T. (1981). "Integer-making" theorems. *Discrete Applied Mathematics*, 3(1), 1–8.
- Cembrano, J., Correa, J. y Verdugo, V. (2022). Multidimensional political apportionment. *PNAS*, 119(15).
- Csiszár, I. (1975). I-divergence geometry of probability distributions and minimization problems. *Annals of
  Probability*, 3(1), 146–158.
- Deming, W. E. y Stephan, F. F. (1940). On a least squares adjustment of a sampled frequency table when the expected
  marginal totals are known. *Annals of Mathematical Statistics*, 11(4), 427–444.
