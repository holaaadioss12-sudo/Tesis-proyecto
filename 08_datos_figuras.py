# -*- coding: utf-8 -*-
"""
=============================================================================
PASO 08 — DATOS RESUMIDOS PARA LAS FIGURAS DEL INFORME
=============================================================================
No entrena nada ni cambia resultados: resume en archivos pequeños lo que ya
calcularon los pasos 02, 04, 04h y 05a, para dibujar las figuras del capítulo 6.

Salida (en la carpeta de cada equipo, CSV con coma y punto decimal):
  08_correlacion.csv     correlación de Spearman entre las 14 variables (medias de
                         las ventanas sin alarma de entrenamiento)
  08_semanal.csv         medianas semanales de las ventanas sin alarma: variables,
                         error del autoencoder y fracción marcada; fracción con alarma
  08_error_niveles.csv   cuantiles del error por nivel de anomalía (validación y prueba)
  08_delta_variables.csv parte del aumento del error que aporta cada variable (Δ %)
  08_auc.csv             AUC de detección con IC 95 % (bootstrap por bloques de 6 h)
"""
import json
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

W = 60
SEED = 42
N_BOOT = 500
BLOQUE = 36                      # 6 h, como en el resto del trabajo
PERCENTIL = 95
LLAVES = ['tramo_id', 'ventana_id']
VARIABLES = ['CM', 'PI', 'PDF', 'PEL', 'T7', 'T8', 'T9',
             'T1', 'T2', 'T5', 'V1', 'V2', 'V3', 'V4']
MEDIAS = [f'{v}_media' for v in VARIABLES]
EVAR = [f'evar_{v}' for v in VARIABLES]
NIVELES = {'0_normal': 'Sin alarma', '1_leve': 'Leve', '2_media': 'Media', '3_grave': 'Grave'}
BANDA = 'banda_N_empinada_natural'


def ruta(nombre):
    return f'{RUTA_EQ}/{nombre}'


def guardar(df, nombre):
    df.to_csv(ruta(nombre), index=False)
    print(f'  guardado {nombre} ({len(df)} filas)')


print('=' * 72)
print(f'PASO 08 — DATOS PARA LAS FIGURAS ({EQUIPO})')
print('=' * 72)
corte = json.load(open(ruta(f'{EQUIPO}_corte_split.json')))
T_TRAIN, T_VAL = pd.Timestamp(corte['T_train']), pd.Timestamp(corte['T_val'])
ventanas = pd.read_csv(ruta(f'{EQUIPO}_ventanas_W{W}.csv'),
                       usecols=LLAVES + ['timestamp_inicio', 'n_reglas_activas'], parse_dates=['timestamp_inicio'])
features = pd.read_csv(ruta(f'{EQUIPO}_features_W{W}.csv'), usecols=LLAVES + MEDIAS)
err = pd.read_csv(ruta(f'{EQUIPO}_error_reconstruccion_W{W}.csv'))
col_err = 'error_reconstruccion' if 'error_reconstruccion' in err.columns else 'err_AE_normales'

d = ventanas.merge(features, on=LLAVES, how='left', validate='one_to_one')
d = d.merge(err[LLAVES + ['conjunto', col_err] + [c for c in EVAR if c in err.columns]],
            on=LLAVES, how='left', validate='one_to_one')
d['conjunto'] = d['conjunto'].fillna('train')
d.loc[d.timestamp_inicio <= T_TRAIN, 'conjunto'] = 'train'
d['alarma'] = d.n_reglas_activas > 0
d['error'] = d[col_err]
quietas_val = d[(d.conjunto == 'val') & ~d.alarma]
umbral = float(np.percentile(quietas_val.error, PERCENTIL))
print(f'Ventanas: {len(d):,} | umbral P{PERCENTIL} del error = {umbral:.5f}')

# 1. correlación entre variables en operación normal (entrenamiento, sin alarma)
normal = d[(d.conjunto == 'train') & ~d.alarma & d[MEDIAS].notna().all(axis=1)]
origen = 'entrenamiento'
if len(normal) < 100:                       # respaldo: si entrenamiento no trae las medias
    normal = d[(d.conjunto == 'val') & ~d.alarma & d[MEDIAS].notna().all(axis=1)]
    origen = 'validación'
corr = normal[MEDIAS].corr(method='spearman')
corr.index = corr.columns = VARIABLES
guardar(corr.round(3).reset_index().rename(columns={'index': 'variable'}), '08_correlacion.csv')
print(f'  correlación con {len(normal):,} ventanas sin alarma de {origen}')
pares = sorted(((VARIABLES[i], VARIABLES[j], corr.iloc[i, j]) for i in range(len(VARIABLES))
                for j in range(i + 1, len(VARIABLES))), key=lambda x: -abs(x[2]))
print('  pares más correlacionados:', ' · '.join(f'{a}-{b} {r:+.2f}' for a, b, r in pares[:6]))

# 2. medianas semanales de las ventanas sin alarma
d['semana'] = d.timestamp_inicio.dt.to_period('W-MON').dt.start_time
q = d[~d.alarma]
sem = pd.DataFrame({
    'n_ventanas': d.groupby('semana').size(),
    'pct_con_alarma': 100 * d.groupby('semana').alarma.mean(),
    'n_sin_alarma': q.groupby('semana').size(),
    'error_mediana': q.groupby('semana').error.median(),
    'pct_sin_alarma_marcadas': 100 * q.assign(m=q.error > umbral).groupby('semana').m.mean(),
})
for v in ['CM', 'PDF', 'PEL', 'T2', 'T7', 'T8', 'V1']:
    sem[v] = q.groupby('semana')[f'{v}_media'].median()
sem['conjunto'] = d.groupby('semana').conjunto.agg(lambda s: s.mode().iloc[0])
sem.loc[sem.error_mediana.isna() | (sem.conjunto == 'train'), 'pct_sin_alarma_marcadas'] = np.nan
sem['umbral_p95'] = umbral
guardar(sem.round(4).reset_index(), '08_semanal.csv')

# 3. error por nivel de anomalía
if os.path.exists(ruta('05a_nivel_ventanas.csv')):
    niv = pd.read_csv(ruta('05a_nivel_ventanas.csv'), usecols=lambda c: c in LLAVES + [BANDA])
    if BANDA in niv.columns:
        e = d.merge(niv, on=LLAVES, how='left')
        e[BANDA] = e[BANDA].fillna('0_normal')
        filas = []
        for conj in ('val', 'test'):
            for cod, nom in NIVELES.items():
                x = e.loc[(e.conjunto == conj) & (e[BANDA] == cod), 'error'].dropna()
                if len(x):
                    p = np.percentile(x, [5, 25, 50, 75, 95])
                    filas.append({'conjunto': conj, 'nivel': nom, 'ventanas': len(x),
                                  'p05': p[0], 'p25': p[1], 'p50': p[2], 'p75': p[3], 'p95': p[4],
                                  'pct_marcadas': 100 * (x > umbral).mean(), 'umbral_p95': umbral})
        guardar(pd.DataFrame(filas).round(5), '08_error_niveles.csv')
    else:
        print(f'  05a_nivel_ventanas.csv no tiene {BANDA}: se omite el error por nivel.')
else:
    print('  falta 05a_nivel_ventanas.csv: se omite el error por nivel.')

# 4. Δ %: parte del aumento del error en las ventanas con alarma que aporta cada variable
if all(c in d.columns for c in EVAR):
    filas = []
    for conj in ('val', 'test'):
        c = d[d.conjunto == conj]
        dif = c.loc[c.alarma, EVAR].mean() - c.loc[~c.alarma, EVAR].mean()
        for v, x in zip(VARIABLES, dif):
            filas.append({'conjunto': conj, 'variable': v, 'pct_delta': 100 * x / dif.sum()})
    delta = pd.DataFrame(filas).round(2)
    guardar(delta, '08_delta_variables.csv')
    for conj in ('val', 'test'):
        t = delta[delta.conjunto == conj].nlargest(3, 'pct_delta')
        print(f'  Δ % {conj}: ' + ' · '.join(f'{r.variable} {r.pct_delta:.0f} %' for r in t.itertuples()))

# 5. AUC de detección con IC 95 % (bootstrap por bloques de 6 h)
mu = quietas_val[MEDIAS].mean()
sd = quietas_val[MEDIAS].std().replace(0, 1.0)
d['z_medias'] = ((d[MEDIAS] - mu) / sd).abs().max(axis=1)
PUNTAJES = {'Autoencoder': 'error', 'z de las medias': 'z_medias'}
if os.path.exists(ruta('04h_pca_ventanas.csv')):
    pca = pd.read_csv(ruta('04h_pca_ventanas.csv'), sep=';', decimal=',', usecols=LLAVES + ['spe_pca', 't2_pca'])
    d = d.merge(pca, on=LLAVES, how='left')
    PUNTAJES.update({'PCA, SPE': 'spe_pca', 'PCA, T²': 't2_pca'})
else:
    print('  falta 04h_pca_ventanas.csv: el AUC se calcula sin el PCA.')
d['bloque'] = d.tramo_id * 100000 + (d.ventana_id - d.groupby('tramo_id').ventana_id.transform('min')) // BLOQUE
rng = np.random.default_rng(SEED)
filas = []
for conj in ('val', 'test'):
    c = d[(d.conjunto == conj) & d[list(PUNTAJES.values())].notna().all(axis=1)].reset_index(drop=True)
    y = c.alarma.to_numpy()
    S = c[list(PUNTAJES.values())].to_numpy()
    idx = list(c.groupby('bloque').indices.values())
    base = [roc_auc_score(y, S[:, k]) for k in range(S.shape[1])]
    boot = []
    for _ in range(N_BOOT):
        sel = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        if y[sel].min() != y[sel].max():
            boot.append([roc_auc_score(y[sel], S[sel, k]) for k in range(S.shape[1])])
    boot = np.array(boot)
    for k, nom in enumerate(PUNTAJES):
        filas.append({'conjunto': conj, 'metodo': nom, 'auc': base[k],
                      'ic_inf': np.percentile(boot[:, k], 2.5), 'ic_sup': np.percentile(boot[:, k], 97.5)})
auc = pd.DataFrame(filas).round(3)
guardar(auc, '08_auc.csv')
print(auc.to_string(index=False))
print('\nListo. Estos archivos solo sirven para dibujar las figuras; no cambian ningún resultado.')
