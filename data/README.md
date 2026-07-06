# Dataset — Modelo Surrogate Informado por Física para Mecánica de Sólidos

Este directorio contiene el dataset de simulaciones FEM generado en la Tarea 1
del proyecto, usado para entrenar y validar el modelo PINN (Tarea 2) y el
modelo de referencia (Tarea 3).

---

## Archivos

| Archivo | Filas | Descripción |
|---|---|---|
| `dataset_fem.csv` | 2789 | Dataset completo (todas las simulaciones exitosas) |
| `dataset_train.csv` | 1952 | Subconjunto de entrenamiento (70 %) |
| `dataset_val.csv` | 418 | Subconjunto de validación (15 %) |
| `dataset_test.csv` | 419 | Subconjunto de prueba (15 %) |

Los tres subconjuntos son una partición disjunta de `dataset_fem.csv` (ningún
registro se repite entre ellos). La división es estratificada por cuartiles
de `sig_zz_MPa` y su representatividad respecto al espacio de parámetros
completo fue verificada mediante un test de Kolmogorov-Smirnov de dos
muestras (p > 0.05 en los 5 parámetros de entrada; ver informe técnico,
sección 2.6).

---

## Formato

Cada fila corresponde a una simulación FEM independiente: una combinación de
los 5 parámetros de entrada, y los 12 valores de salida (deformación y
esfuerzo) evaluados en el punto central de la probeta
(x = b/2, y = e/2, z = L/2).

### Columnas de entrada (parámetros de diseño)

| Columna | Símbolo | Unidad | Rango |
|---|---|---|---|
| `b_mm` | b (ancho) | mm | [1, 10] |
| `e_mm` | e (espesor) | mm | [0.2, 4.0] |
| `L_mm` | L (largo) | mm | [10, 30] |
| `E_GPa` | E (módulo de Young) | GPa | [1, 100] |
| `delta_mm` | δ (desplazamiento prescrito) | mm | [0, 10] |

El coeficiente de Poisson se mantiene fijo en ν = 0.3 para todas las
muestras (no es una columna del dataset, ya que no varía).

### Columnas de salida — tensor de deformaciones (notación de Voigt)

| Columna | Símbolo | Unidad |
|---|---|---|
| `eps_xx` | ε_xx | adimensional |
| `eps_yy` | ε_yy | adimensional |
| `eps_zz` | ε_zz | adimensional |
| `gam_xy` | γ_xy = 2ε_xy | adimensional |
| `gam_xz` | γ_xz = 2ε_xz | adimensional |
| `gam_yz` | γ_yz = 2ε_yz | adimensional |

Nota de convención: las componentes de cizalla se reportan como deformación
angular ingenieril (γ = 2ε), no como la componente tensorial pura (ε), tal
como se especifica en el enunciado del desafío.

### Columnas de salida — tensor de esfuerzos (notación de Voigt)

| Columna | Símbolo | Unidad |
|---|---|---|
| `sig_xx_MPa` | σ_xx | MPa |
| `sig_yy_MPa` | σ_yy | MPa |
| `sig_zz_MPa` | σ_zz | MPa |
| `tau_xy_MPa` | τ_xy | MPa |
| `tau_xz_MPa` | τ_xz | MPa |
| `tau_yz_MPa` | τ_yz | MPa |

---

## Metodología de generación (resumen)

- **Software FEM:** [scikit-fem](https://scikit-fem.readthedocs.io/) (código
  abierto, puro Python), elementos hexaédricos trilineales (Q1).
- **Muestreo:** Latin Hypercube Sampling (LHS), semilla `seed=42`,
  N = 2789 muestras. El tamaño N se derivó de un criterio estadístico
  explícito (error estándar de la media objetivo del 2 %, con el
  coeficiente de variación de σ_zz medido en un estudio piloto de 300
  simulaciones independientes). Ver informe técnico, sección 2.2, para la
  derivación completa.
- **Malla:** adaptiva por muestra, con el número de divisiones en cada eje
  (nx, ny, nz) forzado a ser **impar**, garantizando que exista un elemento
  centrado exactamente en el punto de evaluación (x=b/2, y=e/2, z=L/2).
  Esta corrección fue necesaria para eliminar un artefacto de discretización
  que afectaba a las componentes de cizalla cruzada (γ_xz, γ_yz, τ_xz, τ_yz)
  en versiones anteriores del dataset; ver informe técnico, sección 2.5,
  para el diagnóstico completo.
- **Condiciones de borde:** cara inferior (z=0) empotrada
  (u_x=u_y=u_z=0); cara superior (z=L) con desplazamiento prescrito
  (u_x=0, u_y=0, u_z=δ); caras laterales con tracción libre.
- **Modelo constitutivo:** elasticidad lineal isótropa,
  σ = λ·tr(ε)·I + 2με, con las constantes de Lamé derivadas de E y ν=0.3
  para cada muestra individualmente (E varía por fila; ν es constante).

---

## Verificación de calidad

- **Residuo constitutivo:** los datos satisfacen la ley de Hooke
  exactamente (por construcción, ya que σ se deriva analíticamente de ε
  mediante las constantes de Lamé correspondientes a cada muestra) —
  residuo numérico ≈ 0 en todas las filas.
- **Verificación analítica:** para geometrías esbeltas (L≫b,e), los
  valores de σ_zz convergen a la solución de Saint-Venant σ_zz=Eδ/L con
  error relativo inferior al 1.3 % (ver informe técnico, sección 2.4).
- **Convergencia de malla:** verificada para 3 configuraciones
  geométricas representativas con error relativo en σ_zz inferior al 1 %
  respecto a una malla de referencia mucho más fina (ver informe técnico,
  sección 2.3).

---

## Reproducibilidad

El dataset es completamente reproducible ejecutando el script
`tarea1_completo_explicado.py` (incluido en el repositorio) con la misma
semilla (`seed=42`). El script instala automáticamente sus dependencias
(`scikit-fem`, `scipy`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`) y
no requiere ninguna configuración adicional más allá de un entorno Python
3.10+ estándar.
