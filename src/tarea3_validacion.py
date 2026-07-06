# ═══════════════════════════════════════════════════════════════════════════
#  TAREA 3 — VALIDACIÓN Y ANÁLISIS
#  Evaluación del PINN vs modelo de referencia (MLP) sobre el conjunto de prueba
# ═══════════════════════════════════════════════════════════════════════════
#
#  Este script cubre los 4 bloques exigidos por el enunciado:
#    1. Métricas de precisión predictiva (RMSE_rel, R², MaxAE) — 12 componentes
#    2. Métricas de consistencia física (residuo constitutivo medio)
#    3. Análisis de sensibilidad global (índices de Sobol)
#    4. Eficiencia computacional (tiempo de inferencia vs FEM)
#
#  Insumos: dataset_test.csv (Tarea 1), pinn_model.pt y mlp_baseline_model.pt
#  (Tarea 2).
# ═══════════════════════════════════════════════════════════════════════════

import subprocess, sys
for pkg in ['torch', 'pandas', 'numpy', 'matplotlib', 'SALib']:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', pkg, '-q'])

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from SALib.sample import sobol as sobol_sample
from SALib.analyze import sobol as sobol_analyze
import time

torch.manual_seed(42)
np.random.seed(42)
NU = 0.3

INPUT_COLS  = ['b_mm', 'e_mm', 'L_mm', 'E_GPa', 'delta_mm']
EPS_COLS    = ['eps_xx', 'eps_yy', 'eps_zz', 'gam_xy', 'gam_xz', 'gam_yz']
SIG_COLS    = ['sig_xx_MPa', 'sig_yy_MPa', 'sig_zz_MPa', 'tau_xy_MPa', 'tau_xz_MPa', 'tau_yz_MPa']
OUTPUT_COLS = EPS_COLS + SIG_COLS


# ═══════════════════════════════════════════════════════════════════════════
# 0. CONFIGURACIÓN Y CARGA DE MODELOS
# ═══════════════════════════════════════════════════════════════════════════

DRIVE_FOLDER = 'pinn_surrogate/dataset'

try:
    from google.colab import drive
    drive.mount('/content/drive')
    DATA_PATH = f'/content/drive/MyDrive/{DRIVE_FOLDER}'
except ImportError:
    DATA_PATH = '.'

print(f"Leyendo datos y modelos desde: {DATA_PATH}")
df_test = pd.read_csv(f'{DATA_PATH}/dataset_test.csv')
print(f"  Test: {len(df_test)} filas")


class PINN(nn.Module):
    def __init__(self, hidden=64, n_layers=4):
        super().__init__()
        seq = [nn.Linear(5, hidden), nn.Tanh()]
        for _ in range(n_layers - 1):
            seq += [nn.Linear(hidden, hidden), nn.Tanh()]
        seq += [nn.Linear(hidden, 12)]
        self.net = nn.Sequential(*seq)

    def forward(self, x):
        return self.net(x)


ckpt_pinn = torch.load(f'{DATA_PATH}/pinn_model.pt', map_location='cpu', weights_only=False)
ckpt_mlp  = torch.load(f'{DATA_PATH}/mlp_baseline_model.pt', map_location='cpu', weights_only=False)

model_pinn = PINN()
model_pinn.load_state_dict(ckpt_pinn['model_state'])
model_pinn.eval()

model_mlp = PINN()
model_mlp.load_state_dict(ckpt_mlp['model_state'])
model_mlp.eval()

# Normalización (debe ser la MISMA usada en el entrenamiento — Tarea 2)
X_mean = ckpt_pinn['X_mean']; X_std = ckpt_pinn['X_std']
Y_mean = ckpt_pinn['Y_mean']; Y_std = ckpt_pinn['Y_std']

print(f"Modelos cargados: PINN (alpha={ckpt_pinn['alpha']}, beta={ckpt_pinn['beta']}), MLP baseline")


def predict(model, df):
    """Retorna predicciones DES-normalizadas (unidades físicas) para un DataFrame."""
    X = (df[INPUT_COLS].values - X_mean) / X_std
    X_t = torch.tensor(X, dtype=torch.float32)
    with torch.no_grad():
        pred_norm = model(X_t).numpy()
    pred_phys = pred_norm * Y_std + Y_mean
    return pred_phys  # (N, 12): primeras 6 = eps, últimas 6 = sig [MPa]


pred_pinn = predict(model_pinn, df_test)
pred_mlp  = predict(model_mlp, df_test)
y_true    = df_test[OUTPUT_COLS].values

print(f"Predicciones generadas: PINN {pred_pinn.shape}, MLP {pred_mlp.shape}")


# ═══════════════════════════════════════════════════════════════════════════
# 1. MÉTRICAS DE PRECISIÓN PREDICTIVA
# ═══════════════════════════════════════════════════════════════════════════
#
# Para cada una de las 12 componentes: RMSE relativo, R², MaxAE — según las
# fórmulas EXACTAS del enunciado. epsilon (Tarea 3) evita división por cero
# en componentes de cortante que pueden tomar valores cercanos a cero.
# ═══════════════════════════════════════════════════════════════════════════

EPSILON = 1e-8  # constante pequeña del denominador de RMSE_rel (evita div/0)

def calcular_metricas(y_true_col, y_pred_col):
    """RMSE relativo, R², MaxAE para una sola componente (fórmulas del enunciado)."""
    n = len(y_true_col)
    rmse = np.sqrt(np.mean((y_pred_col - y_true_col) ** 2))
    sigma_q = y_true_col.std()
    rmse_rel = rmse / (sigma_q + EPSILON)

    ss_res = np.sum((y_pred_col - y_true_col) ** 2)
    ss_tot = np.sum((y_true_col - y_true_col.mean()) ** 2)
    r2 = 1 - ss_res / (ss_tot + EPSILON)

    max_ae = np.max(np.abs(y_pred_col - y_true_col))
    return rmse_rel, r2, max_ae


print("\n" + "="*78)
print("1. MÉTRICAS DE PRECISIÓN PREDICTIVA")
print("="*78)

resultados_metricas = []
for i, col in enumerate(OUTPUT_COLS):
    for nombre_modelo, pred in [('PINN', pred_pinn), ('MLP', pred_mlp)]:
        rmse_rel, r2, max_ae = calcular_metricas(y_true[:, i], pred[:, i])
        resultados_metricas.append({
            'componente': col, 'tensor': 'deformación' if i < 6 else 'esfuerzo',
            'modelo': nombre_modelo, 'RMSE_rel': rmse_rel, 'R2': r2, 'MaxAE': max_ae,
        })

df_metricas = pd.DataFrame(resultados_metricas)

# ── Tabla separada: tensor de ESFUERZOS ──────────────────────────────────────
print("\nTabla 1 — Tensor de ESFUERZOS (sig_xx, sig_yy, sig_zz, tau_xy, tau_xz, tau_yz)")
print(f"{'Componente':<14} {'Modelo':<6} {'RMSE_rel':>10} {'R2':>10} {'MaxAE [MPa]':>14}")
print("-"*58)
for _, row in df_metricas[df_metricas['tensor']=='esfuerzo'].iterrows():
    print(f"{row['componente']:<14} {row['modelo']:<6} {row['RMSE_rel']:>10.4f} "
          f"{row['R2']:>10.4f} {row['MaxAE']:>14.4f}")

# ── Tabla separada: tensor de DEFORMACIONES ──────────────────────────────────
print("\nTabla 2 — Tensor de DEFORMACIONES (eps_xx, eps_yy, eps_zz, gam_xy, gam_xz, gam_yz)")
print(f"{'Componente':<14} {'Modelo':<6} {'RMSE_rel':>10} {'R2':>10} {'MaxAE':>14}")
print("-"*58)
for _, row in df_metricas[df_metricas['tensor']=='deformación'].iterrows():
    print(f"{row['componente']:<14} {row['modelo']:<6} {row['RMSE_rel']:>10.4f} "
          f"{row['R2']:>10.4f} {row['MaxAE']:>14.6e}")

df_metricas.to_csv(f'{DATA_PATH}/metricas_precision.csv', index=False)

# ── Gráfico de paridad (predicción vs FEM) para sigma_zz — la más crítica ──
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
idx_szz = OUTPUT_COLS.index('sig_zz_MPa')
for ax, (nombre, pred) in zip(axes, [('PINN', pred_pinn), ('MLP baseline', pred_mlp)]):
    ax.scatter(y_true[:, idx_szz], pred[:, idx_szz], s=12, alpha=0.5, color='#2a78d6')
    lims = [y_true[:, idx_szz].min(), y_true[:, idx_szz].max()]
    ax.plot(lims, lims, 'k--', linewidth=1.5, label='y=x (ideal)')
    ax.set_xlabel('sigma_zz FEM [MPa]'); ax.set_ylabel('sigma_zz predicho [MPa]')
    ax.set_title(f'Paridad — {nombre}'); ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{DATA_PATH}/parity_sigma_zz.png', dpi=150, bbox_inches='tight')
plt.show()


# ═══════════════════════════════════════════════════════════════════════════
# 2. MÉTRICAS DE CONSISTENCIA FÍSICA
# ═══════════════════════════════════════════════════════════════════════════
#
# Residuo constitutivo medio: R_const = (1/N) sum || sigma_hat - C:eps_hat ||_F
# Se calcula en unidades FÍSICAS (Pa), usando lam, mu POR MUESTRA (E varía).
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "="*78)
print("2. MÉTRICAS DE CONSISTENCIA FÍSICA — Residuo constitutivo medio")
print("="*78)

def residuo_constitutivo(pred, df):
    """Calcula ||sigma_hat - C:eps_hat||_F por muestra y su media (Pa)."""
    eps_hat = pred[:, :6]
    sig_hat = pred[:, 6:] * 1e6  # MPa -> Pa

    E_Pa = df['E_GPa'].values * 1e9
    lam = E_Pa * NU / ((1+NU)*(1-2*NU))
    mu  = E_Pa / (2*(1+NU))

    tr_eps = eps_hat[:,0] + eps_hat[:,1] + eps_hat[:,2]
    sig_hooke = np.stack([
        lam*tr_eps + 2*mu*eps_hat[:,0], lam*tr_eps + 2*mu*eps_hat[:,1],
        lam*tr_eps + 2*mu*eps_hat[:,2], mu*eps_hat[:,3], mu*eps_hat[:,4], mu*eps_hat[:,5],
    ], axis=1)

    residuo_frobenius = np.sqrt(np.sum((sig_hat - sig_hooke)**2, axis=1))
    return residuo_frobenius  # (N,) en Pa

R_const_pinn = residuo_constitutivo(pred_pinn, df_test)
R_const_mlp  = residuo_constitutivo(pred_mlp,  df_test)

print(f"\n{'Modelo':<10} {'R_const medio [MPa]':>20} {'R_const medio [%σ_zz]':>24}")
print("-"*56)
sigma_zz_ref = df_test['sig_zz_MPa'].values.std()  # referencia para normalizar
for nombre, R in [('PINN', R_const_pinn), ('MLP', R_const_mlp)]:
    r_mpa = R.mean() / 1e6
    r_pct = r_mpa / sigma_zz_ref * 100
    print(f"{nombre:<10} {r_mpa:>20.4f} {r_pct:>23.2f}%")

mejora = (R_const_mlp.mean() - R_const_pinn.mean()) / R_const_mlp.mean() * 100
print(f"\nReducción del residuo constitutivo del PINN vs MLP: {mejora:.1f}%")

# Guardar
pd.DataFrame({'R_const_PINN_Pa': R_const_pinn, 'R_const_MLP_Pa': R_const_mlp}).to_csv(
    f'{DATA_PATH}/residuo_constitutivo.csv', index=False)


# ═══════════════════════════════════════════════════════════════════════════
# 3. ANÁLISIS DE SENSIBILIDAD GLOBAL — índices de Sobol
# ═══════════════════════════════════════════════════════════════════════════
#
# El enunciado pide cuantificar la sensibilidad de "las salidas" (plural)
# del modelo, y el bloque de introducción exige reportar AMBOS modelos en
# TODAS las métricas. Por lo tanto, el análisis se realiza:
#   (a) para las 12 salidas (no solo sigma_zz), y
#   (b) tanto para el PINN como para el MLP baseline, comparando si el
#       PINN produce patrones de sensibilidad más físicamente coherentes.
#
# Se usa cada red entrenada como SURROGATE BARATO para evaluar el esquema
# de muestreo de Saltelli (SALib), que requiere miles de evaluaciones del
# modelo — inviable con FEM directo, trivial con una red ya entrenada
# (inferencia en microsegundos). Este es precisamente el caso de uso que
# justifica la aceleración computacional del surrogate.
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "="*78)
print("3. ANÁLISIS DE SENSIBILIDAD GLOBAL — Índices de Sobol")
print("="*78)

problem = {
    'num_vars': 5,
    'names': INPUT_COLS,
    'bounds': [
        [1.0, 10.0],    # b_mm
        [0.2, 4.0],     # e_mm
        [10.0, 30.0],   # L_mm
        [1.0, 100.0],   # E_GPa
        [0.0, 10.0],    # delta_mm
    ]
}

N_SOBOL = 512  # tamaño base; total evaluaciones = N*(2*5+2) = 6144
param_values = sobol_sample.sample(problem, N_SOBOL)
print(f"Muestras Sobol generadas: {param_values.shape[0]} (evaluadas con las redes, no con FEM)")

X_sobol = (param_values - X_mean) / X_std
X_sobol_t = torch.tensor(X_sobol, dtype=torch.float32)

def evaluar_sobol(model):
    """Evalúa el modelo en todas las muestras de Sobol y retorna (N,12) físico."""
    with torch.no_grad():
        Y_norm = model(X_sobol_t).numpy()
    return Y_norm * Y_std + Y_mean

Y_sobol_pinn = evaluar_sobol(model_pinn)
Y_sobol_mlp  = evaluar_sobol(model_mlp)

# ── Calcular Sobol para las 12 salidas, en ambos modelos ─────────────────────
resultados_sobol = []
for i, col in enumerate(OUTPUT_COLS):
    Si_pinn = sobol_analyze.analyze(problem, Y_sobol_pinn[:, i], print_to_console=False)
    Si_mlp  = sobol_analyze.analyze(problem, Y_sobol_mlp[:, i],  print_to_console=False)
    for j, nombre in enumerate(INPUT_COLS):
        resultados_sobol.append({
            'salida': col, 'parametro': nombre,
            'S1_PINN': Si_pinn['S1'][j], 'ST_PINN': Si_pinn['ST'][j],
            'S1_MLP':  Si_mlp['S1'][j],  'ST_MLP':  Si_mlp['ST'][j],
        })

df_sobol = pd.DataFrame(resultados_sobol)
df_sobol.to_csv(f'{DATA_PATH}/sobol_indices.csv', index=False)

# ── Reporte detallado para sigma_zz y eps_zz (representativas de cada tensor) ──
for col_rep in ['sig_zz_MPa', 'eps_zz']:
    sub = df_sobol[df_sobol['salida']==col_rep]
    print(f"\nÍndices de Sobol para {col_rep}:")
    print(f"{'Parámetro':<10} {'S1_PINN':>10} {'ST_PINN':>10} {'S1_MLP':>10} {'ST_MLP':>10}")
    print("-"*54)
    for _, row in sub.iterrows():
        print(f"{row['parametro']:<10} {row['S1_PINN']:>10.4f} {row['ST_PINN']:>10.4f} "
              f"{row['S1_MLP']:>10.4f} {row['ST_MLP']:>10.4f}")

# ── Resumen agregado: parámetro dominante por salida, ambos modelos ──────────
print(f"\nParámetro dominante (mayor ST) por salida — PINN vs MLP:")
print(f"{'Salida':<14} {'Dominante PINN':>16} {'Dominante MLP':>16} {'¿Coinciden?':>12}")
print("-"*60)
for col in OUTPUT_COLS:
    sub = df_sobol[df_sobol['salida']==col]
    dom_pinn = sub.loc[sub['ST_PINN'].idxmax(), 'parametro']
    dom_mlp  = sub.loc[sub['ST_MLP'].idxmax(),  'parametro']
    coincide = 'Sí' if dom_pinn == dom_mlp else 'No'
    print(f"{col:<14} {dom_pinn:>16} {dom_mlp:>16} {coincide:>12}")

print(f"""
Interpretación física: para sigma_zz y eps_zz se espera que E_GPa y
delta_mm dominen la sensibilidad (consistente con sigma_zz ~ E*delta/L,
verificado analíticamente en la Tarea 1). Si el PINN muestra esta
dependencia de forma más nítida que el MLP (mayor concentración de ST en
E y delta, menor dispersión en parámetros físicamente irrelevantes), esto
es evidencia adicional de que el PINN aprendió una relación físicamente
coherente, no solo un ajuste estadístico arbitrario.
""")

# ── Gráfico: sensibilidad de sigma_zz y eps_zz, PINN vs MLP ──────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for ax, col_rep in zip(axes, ['sig_zz_MPa', 'eps_zz']):
    sub = df_sobol[df_sobol['salida']==col_rep]
    x_pos = np.arange(len(INPUT_COLS))
    ax.bar(x_pos - 0.2, sub['ST_PINN'], width=0.4, label='PINN (ST)', color='#2a78d6')
    ax.bar(x_pos + 0.2, sub['ST_MLP'],  width=0.4, label='MLP (ST)',  color='#e34948')
    ax.set_xticks(x_pos); ax.set_xticklabels(INPUT_COLS, rotation=20)
    ax.set_ylabel('Índice de Sobol total (ST)')
    ax.set_title(f'Sensibilidad de {col_rep}')
    ax.legend(); ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig(f'{DATA_PATH}/sobol_indices.png', dpi=150, bbox_inches='tight')
plt.show()
print(f"Guardado: sobol_indices.csv (12 salidas x 5 parámetros x 2 modelos), sobol_indices.png")


# ═══════════════════════════════════════════════════════════════════════════
# 4. EFICIENCIA COMPUTACIONAL
# ═══════════════════════════════════════════════════════════════════════════
#
# Se mide el tiempo de inferencia del PINN por muestra (promediado sobre
# muchas repeticiones para reducir ruido de medición), y se compara contra
# el tiempo de una simulación FEM MEDIDO EN VIVO en esta misma sesión —
# no un valor asumido — corriendo el mismo solver scikit-fem de la Tarea 1
# sobre una muestra representativa de configuraciones del conjunto de
# prueba. Esto asegura que el factor de aceleración reportado es
# reproducible y trazable, no una constante arbitraria.
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "="*78)
print("4. EFICIENCIA COMPUTACIONAL — Inferencia PINN vs FEM (medición en vivo)")
print("="*78)

# ── Tiempo de inferencia de la red (PINN y MLP, para comparación completa) ──
N_REPS = 1000
X_test_t = torch.tensor((df_test[INPUT_COLS].values - X_mean) / X_std, dtype=torch.float32)

def medir_tiempo_inferencia(model, N_REPS=1000):
    with torch.no_grad():
        _ = model(X_test_t[:10])  # calentamiento
    t0 = time.time()
    with torch.no_grad():
        for _ in range(N_REPS):
            _ = model(X_test_t)
    t_total = time.time() - t0
    return t_total / (N_REPS * len(df_test)) * 1e6  # microsegundos/muestra

t_por_muestra_pinn = medir_tiempo_inferencia(model_pinn)
t_por_muestra_mlp  = medir_tiempo_inferencia(model_mlp)

# ── Tiempo FEM: MEDIDO EN VIVO, no asumido ───────────────────────────────────
# Se reutiliza el mismo solver scikit-fem de la Tarea 1 (malla 'medium',
# la misma adoptada para generar el dataset), corriendo sobre N_FEM_SAMPLES
# configuraciones tomadas del propio conjunto de prueba, para que el tiempo
# medido sea representativo del costo real de generar estos datos.
try:
    from skfem import (MeshHex, Basis, BilinearForm, ElementVectorH1,
                        ElementHex1, enforce)
    from skfem.helpers import sym_grad, trace, ddot
    from scipy.sparse.linalg import spsolve
except ImportError:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'scikit-fem', '-q'])
    from skfem import (MeshHex, Basis, BilinearForm, ElementVectorH1,
                        ElementHex1, enforce)
    from skfem.helpers import sym_grad, trace, ddot
    from scipy.sparse.linalg import spsolve

MESH_MEDIUM = {'div': 3, 'nx_max': 6, 'ny_max': 4, 'nz_max': 14}

def run_fem_rapido(b_m, e_m, L_m, E, delta_m, nu=NU, mesh_cfg=MESH_MEDIUM):
    """Misma implementación exacta que en la Tarea 1 (malla 'medium')."""
    lam = E*nu/((1+nu)*(1-2*nu)); mu = E/(2*(1+nu))
    h  = min(b_m, e_m) / mesh_cfg['div']
    nx = max(3, min(mesh_cfg['nx_max'], round(b_m/h)))
    ny = max(2, min(mesh_cfg['ny_max'], round(e_m/h)))
    nz = max(5, min(mesh_cfg['nz_max'], round(L_m/h)))
    mesh = MeshHex.init_tensor(
        np.linspace(0,b_m,nx+1), np.linspace(0,e_m,ny+1), np.linspace(0,L_m,nz+1)
    ).with_boundaries({'bottom': lambda x: x[2]<1e-14, 'top': lambda x: x[2]>L_m*(1-1e-10)})
    elem = ElementVectorH1(ElementHex1()); basis = Basis(mesh, elem)
    @BilinearForm
    def K_form(u,v,_):
        eu,ev = sym_grad(u), sym_grad(v)
        return lam*trace(eu)*trace(ev) + 2*mu*ddot(eu,ev)
    K = K_form.assemble(basis)
    dofs_bot = basis.get_dofs('bottom'); dofs_top = basis.get_dofs('top')
    u_bc = np.zeros(basis.N); u_bc[dofs_top.nodal['u^3']] = delta_m
    D_fixed = np.unique(np.concatenate([dofs_bot.all(), dofs_top.nodal['u^1'],
                                          dofs_top.nodal['u^2'], dofs_top.nodal['u^3']]))
    K_bc, f_bc = enforce(K, np.zeros(basis.N), x=u_bc, D=D_fixed)
    u_sol = spsolve(K_bc, f_bc)
    return u_sol  # no necesitamos post-procesar para medir tiempo

N_FEM_SAMPLES = min(20, len(df_test))  # muestra representativa del test set
print(f"\nMidiendo tiempo FEM real sobre {N_FEM_SAMPLES} configuraciones del test set...")

t_fem_list = []
for i in range(N_FEM_SAMPLES):
    row = df_test.iloc[i]
    b_m, e_m, L_m = row['b_mm']*1e-3, row['e_mm']*1e-3, row['L_mm']*1e-3
    E_Pa, delta_m = row['E_GPa']*1e9, row['delta_mm']*1e-3
    t0 = time.time()
    run_fem_rapido(b_m, e_m, L_m, E_Pa, delta_m)
    t_fem_list.append(time.time() - t0)

T_FEM_MEDIDO_S = np.mean(t_fem_list)
T_FEM_STD_S    = np.std(t_fem_list)
print(f"Tiempo FEM medido: {T_FEM_MEDIDO_S*1000:.1f} +/- {T_FEM_STD_S*1000:.1f} ms "
      f"(media +/- std, N={N_FEM_SAMPLES} configuraciones reales del test set)")

factor_pinn = T_FEM_MEDIDO_S / (t_por_muestra_pinn / 1e6)
factor_mlp  = T_FEM_MEDIDO_S / (t_por_muestra_mlp / 1e6)

print(f"""
{'Modelo':<10} {'Tiempo/muestra':>18} {'Factor de aceleración':>22}
{'-'*52}
{'PINN':<10} {f'{t_por_muestra_pinn:.2f} us':>18} {f'{factor_pinn:,.0f}x':>22}
{'MLP':<10} {f'{t_por_muestra_mlp:.2f} us':>18} {f'{factor_mlp:,.0f}x':>22}

Tiempo FEM equivalente (medido en vivo, no asumido): {T_FEM_MEDIDO_S*1000:.1f} ms

Este factor de aceleración es lo que justifica el uso del surrogate para
tareas que requieren miles de evaluaciones (como el análisis de Sobol de
la sección 3, con 6144 evaluaciones), inviables con FEM directo en tiempo
razonable: 6144 evaluaciones FEM tomarían ~{6144*T_FEM_MEDIDO_S/60:.1f} minutos,
mientras que con el PINN toman una fracción de segundo.
""")


# ═══════════════════════════════════════════════════════════════════════════
# RESUMEN FINAL
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "="*78)
print("TAREA 3 COMPLETA — resumen de archivos generados")
print("="*78)
print(f"""
  metricas_precision.csv      -- RMSE_rel, R2, MaxAE para las 12 componentes
  residuo_constitutivo.csv    -- R_const por muestra, PINN vs MLP
  sobol_indices.csv           -- Sobol para las 12 salidas, PINN y MLP
  parity_sigma_zz.png         -- gráfico de paridad PINN vs MLP
  sobol_indices.png           -- sensibilidad de sigma_zz y eps_zz, PINN vs MLP
""")

