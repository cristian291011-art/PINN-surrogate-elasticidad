# Modelo Surrogate Informado por Física para Mecánica de Sólidos

Implementación completa del desafío técnico: una red neuronal informada por
física (PINN) que predice los tensores de esfuerzo y deformación en el punto
central de una probeta prismática bajo elasticidad lineal isótropa, entrenada
con datos generados por simulación de elementos finitos (FEM).

**Autor:** Cristian Jhonatan Córdova Espinoza · D+Imac Lab S.A.C.

---

## Estructura del repositorio

```
.
├── src/
│   ├── tarea1_fem_dataset.py        # Generación del dataset FEM (Tarea 1)
│   ├── tarea2_pinn_training.py      # Entrenamiento del PINN (Tarea 2)
│   └── tarea3_validacion.py         # Validación y análisis (Tarea 3)
├── notebooks/
│   └── notebook_demo.ipynb          # Notebook de demostración interactivo (E4)
├── data/
│   └── README.md                    # Formato y convenciones del dataset (E2)
├── docs/
│   └── informe_tecnico_PINN.docx    # Informe técnico completo (E3)
├── figures/                          # Figuras finales verificadas (Tareas 1-3)
├── requirements.txt                  # Dependencias (pip)
├── environment.yml                   # Dependencias (conda, alternativa)
└── README.md                         # Este archivo
```

---

## Instalación

### Opción A — pip (recomendada para Google Colab)

```bash
pip install -r requirements.txt
```

### Opción B — conda

```bash
conda env create -f environment.yml
conda activate pinn-surrogate
```

Ambas opciones instalan exactamente las mismas versiones mínimas de librería
usadas durante el desarrollo y validación de este proyecto. Cada script en
`src/` también instala sus propias dependencias automáticamente al ejecutarse
(vía `pip install` en la primera celda/bloque), por lo que la instalación
manual es opcional si se ejecuta en Google Colab.

---

## Cómo ejecutar el pipeline completo

Los tres scripts están diseñados para ejecutarse en **Google Colab**, en
orden, guardando sus resultados en una carpeta compartida de Google Drive
(`pinn_surrogate/dataset` por defecto). También corren localmente sin Drive,
guardando los resultados en el directorio de trabajo.

### 1. Generación del dataset (Tarea 1)

```bash
python src/tarea1_fem_dataset.py
```

Genera `dataset_fem.csv`, `dataset_train.csv`, `dataset_val.csv`,
`dataset_test.csv` y las figuras de convergencia de malla y representatividad
del split. Tiempo estimado: ~25-30 minutos (2789 simulaciones FEM,
secuencial). Ver `data/README.md` para el formato completo de las columnas.

### 2. Entrenamiento del PINN (Tarea 2)

```bash
python src/tarea2_pinn_training.py
```

Requiere los archivos generados en el paso 1. Realiza la búsqueda en grilla
de hiperparámetros (α, β), entrena el modelo PINN óptimo y el modelo de
referencia (MLP sin términos físicos), y guarda `pinn_model.pt` y
`mlp_baseline_model.pt`. Tiempo estimado: pocos minutos en GPU (T4 o
superior), algo más en CPU.

### 3. Validación y análisis (Tarea 3)

```bash
python src/tarea3_validacion.py
```

Requiere los archivos generados en los pasos 1 y 2. Calcula las métricas de
precisión, el residuo constitutivo, el análisis de sensibilidad de Sobol
(12 salidas, ambos modelos) y el factor de aceleración computacional
(medido en vivo contra FEM real).

### 4. Notebook de demostración (E4)

Abrir `notebooks/notebook_demo.ipynb` en Jupyter o Google Colab. Permite
cargar los modelos entrenados y obtener predicciones para cualquier
combinación de parámetros de entrada, con verificación física automática.

---

## Resumen de resultados principales

| Métrica | PINN | MLP (referencia) |
|---|---|---|
| Residuo constitutivo medio | 439.3 MPa (3.07 %) | 1410.7 MPa (9.85 %) |
| R² en σ_zz (conjunto de prueba) | 0.997 | 0.989 |
| Factor de aceleración vs FEM | ~5.5 × 10⁵× | ~5.5 × 10⁵× |

Ver `docs/informe_tecnico_PINN.docx` para la discusión completa,
incluyendo el diagnóstico y corrección de un artefacto de discretización de
malla detectado durante la validación (sección 2.5 del informe).

---

## Reproducibilidad

Todas las semillas aleatorias están fijadas explícitamente en cada script
(`seed=42` para el muestreo LHS y las divisiones train/val/test; `seed=42`
para la inicialización de PyTorch). Ejecutar los tres scripts en orden con
un entorno instalado según este README debería reproducir los resultados
reportados en el informe técnico dentro del margen de variabilidad normal
de mediciones de tiempo de cómputo (que dependen del hardware disponible).
