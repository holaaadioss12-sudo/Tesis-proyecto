# -*- coding: utf-8 -*-
"""
=============================================================================
PASO 06c — ANTICIPACIÓN CON EVIDENCIA ACUMULADA (EWMA)
=============================================================================
¿Avisa antes el modelo si, en vez del error de una sola ventana, se acumula la
evidencia de las ventanas recientes con un promedio móvil exponencialmente
ponderado (EWMA), como en el control estadístico de procesos (Roberts, 1959;
Lucas y Saccucci, 1990)? La idea es que una desviación pequeña y persistente,
como un filtro que se va tapando, no se ve en una ventana sola pero sí al
sumar varias.

Se evalúa solo sobre ventanas en calma, con al menos 60 min sin ninguna alarma
en su tramo: así, toda alarma que siga es una alarma NUEVA y no una
reactivación. La pregunta es si empieza una alarma en los próximos 30 min,
1 h o 2 h.

Candidatos (todos usan solo el pasado y el presente):
  error        error de la ventana actual (lo que usan los pasos 04 y 06)
  ewma_L       EWMA del error sobre todas las ventanas del tramo
  ewmaq_L      EWMA del error solo sobre las ventanas sin alarma (deriva lenta)
  ewmaqv_L     máximo entre variables del EWMA, solo sobre ventanas sin alarma,
               del error de cada variable dividido por su P95 de validación
con L = 0,3 · 0,1 · 0,05 (vida media de unos 20 min, 1,1 h y 2,3 h).

Líneas base, con la misma oportunidad de elección:
  z de las medias, con las mismas tres transformaciones (z, ewma_z_L, ewmaq_z_L)
  historia: cuánto hace que terminó la última alarma (más reciente, más riesgo)

Decisión: en cada familia, el candidato con mayor AUC de VALIDACIÓN a 1 h.
Prueba solo se informa, con intervalos del 95 % por bootstrap de tramos.

Entrada:  {EQUIPO}_ventanas_W60.csv y {EQUIPO}_features_W60.csv (paso 02),
          {EQUIPO}_error_reconstruccion_W60.csv (paso 04)
Salida:   06c_auc_candidatos.csv, 06c_resumen.csv
"""
import os

try:
    from google.colab import drive
    drive.mount('/content/drive')
    RUTA_BASE = '/content/drive/MyDrive/tesis_chancadores'
except ImportError:
    RUTA_BASE = os.environ.get('RUTA_BASE', '.')

EQUIPO = os.environ.get('EQUIPO', 'CR010')
RUTA_EQ = RUTA_BASE if EQUIPO == 'CR010' else f'{RUTA_BASE}/{EQUIPO}'
if EQUIPO == 'CR010' and os.path.isdir(f'{RUTA_BASE}/CR010'):
    RUTA_EQ = f'{RUTA_BASE}/CR010'
print(f'Equipo: {EQUIPO} | carpeta de trabajo: {RUTA_EQ}')

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


# =============================================================================
# 0. CONSTANTES (fijadas antes de ver los resultados)
# =============================================================================
W = 60
SEED = 42
N_BOOT = 1000
CALMA = 6                                   # 60 min sin alarmas: lo que sigue es una alarma nueva
HORIZONTES = {3: '30 min', 6: '1 h', 12: '2 h'}
H_PRINCIPAL = 6
LAMBDAS = [0.3, 0.1, 0.05]
PERCENTIL = 95
MIN_CLASE = 20                              # ventanas mínimas por clase para calcular un AUC
LLAVES = ['tramo_id', 'ventana_id']
VARIABLES = ['CM', 'PI', 'PDF', 'PEL', 'T7', 'T8', 'T9',
             'T1', 'T2', 'T5', 'V1', 'V2', 'V3', 'V4']
EVAR = [f'evar_{v}' for v in VARIABLES]
MEDIAS = [f'{v}_media' for v in VARIABLES]

ARCHIVO_VENTANAS = f'{RUTA_EQ}/{EQUIPO}_ventanas_W{W}.csv'
ARCHIVO_FEATURES = f'{RUTA_EQ}/{EQUIPO}_features_W{W}.csv'
ARCHIVO_ERROR = f'{RUTA_EQ}/{EQUIPO}_error_reconstruccion_W{W}.csv'
SALIDA_AUC = f'{RUTA_EQ}/06c_auc_candidatos.csv'
SALIDA_RESUMEN = f'{RUTA_EQ}/06c_resumen.csv'


def guardar(df, ruta):
    df.to_csv(ruta, sep=';', decimal=',', index=False, encoding='utf-8-sig')
    print(f'Guardado: {ruta}')


# =============================================================================
# 1. CARGA
# =============================================================================
print('=' * 72)
print(f'PASO 06c — ANTICIPACIÓN CON EVIDENCIA ACUMULADA ({EQUIPO})')
print('=' * 72)

ventanas = pd.read_csv(ARCHIVO_VENTANAS, usecols=LLAVES + ['n_reglas_activas'])
err = pd.read_csv(ARCHIVO_ERROR)
col_err = 'error_reconstruccion' if 'error_reconstruccion' in err.columns else 'err_AE_normales'
faltan = [c for c in [col_err, 'conjunto'] + EVAR if c not in err.columns]
if faltan:
    raise SystemExit(f'Al archivo del paso 04 le faltan columnas: {faltan}. Corre el paso 04 primero.')
features = pd.read_csv(ARCHIVO_FEATURES, usecols=LLAVES + MEDIAS)

# Historia de alarmas con TODO el registro del tramo (entrenamiento incluido):
# racha = cuántas ventanas seguidas sin alarma terminan en esta (0 si tiene alarma).
v = ventanas.sort_values(LLAVES).reset_index(drop=True)
_al = (v.n_reglas_activas > 0).to_numpy()
_tr, _id = v.tramo_id.to_numpy(), v.ventana_id.to_numpy()
racha = np.zeros(len(v), dtype=int)
for i in range(len(v)):
    if _al[i]:
        continue
    seguida = i > 0 and _tr[i] == _tr[i - 1] and _id[i] == _id[i - 1] + 1
    racha[i] = racha[i - 1] + 1 if seguida else 1
v['racha'] = racha

d = (err[LLAVES + ['conjunto', col_err] + EVAR]
     .merge(v[LLAVES + ['n_reglas_activas', 'racha']], on=LLAVES, how='left', validate='one_to_one')
     .merge(features, on=LLAVES, how='left', validate='one_to_one')
     .sort_values(LLAVES).reset_index(drop=True))
assert d.n_reglas_activas.notna().all(), 'Hay ventanas del paso 04 que no están en el archivo de ventanas.'
assert (d.groupby('tramo_id').ventana_id.diff().dropna() == 1).all(), \
    'ventana_id no es contiguo dentro de algún tramo: el paso 04 no evaluó todas las ventanas.'
d['alarma'] = d.n_reglas_activas > 0
d['error'] = d[col_err]
print(f'Ventanas de validación y prueba: {len(d):,} en {d.tramo_id.nunique():,} tramos')


# =============================================================================
# 2. PUNTAJES (solo pasado y presente)
# =============================================================================
ref = d[(d.conjunto == 'val') & ~d.alarma]           # ventanas sin alarma de validación
mu, sd = ref[MEDIAS].mean(), ref[MEDIAS].std().replace(0, 1.0)
zj = ((d[MEDIAS] - mu) / sd).abs()
d['z'] = zj.max(axis=1)
p95_var = ref[EVAR].quantile(PERCENTIL / 100).clip(lower=1e-12)
ratio = d[EVAR] / p95_var.to_numpy()


def ewma(serie, lam, solo_quietas):
    """EWMA dentro de cada tramo. Con solo_quietas, las ventanas con alarma no
    actualizan el promedio (mantienen el último valor): mide la deriva lenta de
    la operación sin mezclarla con la historia de alarmas."""
    x = serie.where(~d.alarma) if solo_quietas else serie
    return x.groupby(d.tramo_id).transform(
        lambda s: s.ewm(alpha=lam, adjust=False, ignore_na=True).mean())


AE, Z = ['error'], ['z']
for lam in LAMBDAS:
    sfx = f'{lam:g}'
    d[f'ewma_{sfx}'] = ewma(d.error, lam, False)
    d[f'ewmaq_{sfx}'] = ewma(d.error, lam, True)
    d[f'ewmaqv_{sfx}'] = pd.concat([ewma(ratio[c], lam, True) for c in EVAR], axis=1).max(axis=1)
    d[f'ewma_z_{sfx}'] = ewma(d.z, lam, False)
    d[f'ewmaq_z_{sfx}'] = ewma(d.z, lam, True)
    AE += [f'ewma_{sfx}', f'ewmaq_{sfx}', f'ewmaqv_{sfx}']
    Z += [f'ewma_z_{sfx}', f'ewmaq_z_{sfx}']
d['historia'] = -d.racha.astype(float)        # menos tiempo desde la última alarma, más riesgo

# ¿Empieza una alarma en las próximas h ventanas del mismo tramo?
g = d.groupby('tramo_id')
for h in HORIZONTES:
    fut = pd.concat([g.alarma.shift(-j) for j in range(1, h + 1)], axis=1)
    d[f'y_{h}'] = np.where(fut.isna().any(axis=1), np.nan,
                           fut.fillna(False).astype(bool).any(axis=1).astype(float))

calma = d[~d.alarma & (d.racha >= CALMA)].copy()
print(f'Ventanas en calma (al menos {CALMA * 10} min sin alarmas): '
      f'validación {int((calma.conjunto == "val").sum()):,} | prueba {int((calma.conjunto == "test").sum()):,}')


# =============================================================================
# 3. AUC DE CADA CANDIDATO
# =============================================================================
def auc(df, col, h):
    q = df[df[f'y_{h}'].notna()]
    n1 = int(q[f'y_{h}'].sum())
    n0 = len(q) - n1
    if n1 < MIN_CLASE or n0 < MIN_CLASE:
        return np.nan, n1, n0
    return roc_auc_score(q[f'y_{h}'], q[col]), n1, n0


filas = []
for conj in ('val', 'test'):
    sub = calma[calma.conjunto == conj]
    for h, txt in HORIZONTES.items():
        for col in AE + Z + ['historia']:
            a, n1, n0 = auc(sub, col, h)
            familia = 'autoencoder' if col in AE else ('z de las medias' if col in Z else 'historia')
            filas.append({'conjunto': conj, 'horizonte': txt, 'familia': familia, 'candidato': col,
                          'ventanas_con_alarma_nueva': n1, 'ventanas_sin': n0,
                          'auc': round(a, 3) if a == a else np.nan})
tabla = pd.DataFrame(filas)
guardar(tabla, SALIDA_AUC)

val_h = tabla[(tabla.conjunto == 'val') & (tabla.horizonte == HORIZONTES[H_PRINCIPAL])]
if val_h.auc.isna().all():
    raise SystemExit(f'Validación no tiene al menos {MIN_CLASE} ventanas en calma seguidas por una '
                     f'alarma nueva a {HORIZONTES[H_PRINCIPAL]}: no se puede elegir. Se informa así.')
elegido = val_h[val_h.familia == 'autoencoder'].sort_values('auc', ascending=False).candidato.iloc[0]
elegido_z = val_h[val_h.familia == 'z de las medias'].sort_values('auc', ascending=False).candidato.iloc[0]
print(f'\nElegidos en validación a {HORIZONTES[H_PRINCIPAL]}: autoencoder = {elegido} | z de las medias = {elegido_z}')
print('\nAUC de validación a 1 h, familia del autoencoder:')
print(val_h[val_h.familia == 'autoencoder'][['candidato', 'auc']].to_string(index=False))


# =============================================================================
# 4. PRUEBA: AUC CON INTERVALOS Y DIFERENCIAS PAREADAS (bootstrap de tramos)
# =============================================================================
rng = np.random.default_rng(SEED)
COMPARA = [elegido, 'error', elegido_z, 'historia']
te = calma[calma.conjunto == 'test'].reset_index(drop=True)
idx_tramo = list(te.groupby('tramo_id').indices.values())

resumen = []
for h, txt in HORIZONTES.items():
    ok = te[f'y_{h}'].notna().to_numpy()
    y = te[f'y_{h}'].to_numpy()
    S = te[COMPARA].to_numpy()
    n1 = int(np.nansum(y))
    n0 = int(ok.sum()) - n1
    if n1 < MIN_CLASE or n0 < MIN_CLASE:
        print(f'  {txt}: prueba sin suficientes ventanas ({n1} con alarma nueva, {n0} sin); no se informa.')
        continue
    base = np.array([roc_auc_score(y[ok], S[ok, k]) for k in range(len(COMPARA))])
    boot = []
    for _ in range(N_BOOT):
        sel = np.concatenate([idx_tramo[i] for i in rng.integers(0, len(idx_tramo), len(idx_tramo))])
        sel = sel[ok[sel]]
        yy = y[sel]
        if yy.min() == yy.max():
            continue
        boot.append([roc_auc_score(yy, S[sel, k]) for k in range(len(COMPARA))])
    boot = np.array(boot)
    ic = lambda x: (round(float(np.percentile(x, 2.5)), 3), round(float(np.percentile(x, 97.5)), 3))
    fila = {'horizonte': txt, 'ventanas_con_alarma_nueva': n1, 'ventanas_sin': n0,
            'elegido': elegido, 'auc_elegido': round(base[0], 3), 'ic_elegido': ic(boot[:, 0]),
            'auc_error_ventana': round(base[1], 3), 'ic_error_ventana': ic(boot[:, 1]),
            'auc_z_elegido': round(base[2], 3), 'auc_historia': round(base[3], 3),
            'dif_vs_error_ventana': round(base[0] - base[1], 3), 'ic_dif_vs_error': ic(boot[:, 0] - boot[:, 1]),
            'dif_vs_z': round(base[0] - base[2], 3), 'ic_dif_vs_z': ic(boot[:, 0] - boot[:, 2]),
            'dif_vs_historia': round(base[0] - base[3], 3), 'ic_dif_vs_historia': ic(boot[:, 0] - boot[:, 3])}
    # riesgo relativo con el umbral P95 de las ventanas en calma de validación
    if h == H_PRINCIPAL:
        u = float(np.percentile(calma.loc[calma.conjunto == 'val', elegido], PERCENTIL))
        m = te[elegido].to_numpy() > u
        def rr(sel):
            a, b = y[sel][m[sel]], y[sel][~m[sel]]
            return a.mean() / b.mean() if len(a) and len(b) and b.mean() > 0 else np.nan
        todos = np.flatnonzero(ok)
        rr_boot = []
        for _ in range(N_BOOT):
            sel = np.concatenate([idx_tramo[i] for i in rng.integers(0, len(idx_tramo), len(idx_tramo))])
            rr_boot.append(rr(sel[ok[sel]]))
        rr_boot = np.array(rr_boot, dtype=float)
        rr_boot = rr_boot[np.isfinite(rr_boot)]
        fila.update({'pct_marcadas_prueba': round(100 * m[ok].mean(), 1), 'riesgo_relativo': round(rr(todos), 2),
                     'ic_riesgo_relativo': ic(rr_boot) if len(rr_boot) else (np.nan, np.nan)})
    resumen.append(fila)
    print(f'\n  {txt}: {n1} ventanas en calma seguidas por una alarma nueva, {n0} no.')
    print(f'    AUC {elegido} = {fila["auc_elegido"]} {fila["ic_elegido"]} | error de la ventana = '
          f'{fila["auc_error_ventana"]} {fila["ic_error_ventana"]}')
    print(f'    diferencia frente al error de la ventana: {fila["dif_vs_error_ventana"]:+} {fila["ic_dif_vs_error"]}')
    print(f'    diferencia frente a z de las medias ({elegido_z}): {fila["dif_vs_z"]:+} {fila["ic_dif_vs_z"]}')
    print(f'    diferencia frente a la historia de alarmas: {fila["dif_vs_historia"]:+} {fila["ic_dif_vs_historia"]}')
    if 'riesgo_relativo' in fila:
        print(f'    con el umbral P95: marca el {fila["pct_marcadas_prueba"]} % de las ventanas en calma; '
              f'riesgo relativo = {fila["riesgo_relativo"]} {fila["ic_riesgo_relativo"]}')

if resumen:
    guardar(pd.DataFrame(resumen), SALIDA_RESUMEN)
print('\nLectura: una diferencia es significativa si su intervalo no incluye el cero; el riesgo')
print('relativo, si su intervalo está sobre 1. Se informa lo que salga, mejore o no.')
