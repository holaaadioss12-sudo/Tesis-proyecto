# -*- coding: utf-8 -*-
"""
=============================================================================
PASO 08b — FIGURAS DEL INFORME (formato de la tesis de H. Ayala Peñailillo)
=============================================================================
Lee los resúmenes del paso 08 (08_*.csv de cada equipo) y guarda en
tesis_chancadores/figuras_informe las Figuras 6.1 a 6.3, B.1 a B.3 y D.1.
La celda 7, opcional, lee los datos limpios del paso 01 y guarda los
histogramas de las variables (Figuras B.4 a B.6).
Estilo: el predeterminado de matplotlib, con títulos, cuadrícula y la escala
roja por tramos de la matriz de correlación de esa tesis.
En Colab se puede correr completo o copiar cada sección como una celda.
"""
# ============================== Celda 1: preparación (córrela siempre primero)
try:
    from google.colab import drive
    drive.mount('/content/drive')
    R = '/content/drive/MyDrive/tesis_chancadores'
except ImportError:
    import os; R = os.environ['RUTA_BASE']

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import ListedColormap, to_rgb
from matplotlib.ticker import FuncFormatter, FixedLocator, NullLocator

# Formato de las figuras de la tesis de Héctor Ayala: estilo predeterminado de matplotlib
# (letra DejaVu Sans; azul, naranjo y verde), título sobre la figura, cuadrícula y marco completo.
plt.rcdefaults()
plt.rcParams.update({'font.size': 9, 'legend.fontsize': 8, 'axes.axisbelow': True})
AZUL, NARANJO, VERDE = 'tab:blue', 'tab:orange', 'tab:green'

# Escala de la matriz de correlación de Héctor: rojo en los extremos y beige al centro, por tramos.
ROJOS = ['#ff0000', '#fd4717', '#fc652d', '#fa7e44', '#f7935c', '#f59f6c',
         '#f3ab7d', '#f1b68e', '#f0bd99', '#eec4a5', '#edcab1', '#ebd1bd']
MAPA_CORR = ListedColormap(ROJOS + ROJOS[-2::-1])   # de −1 a 1: 23 tramos
MAPA_SEC = ListedColormap(ROJOS[::-1])              # de 0 al máximo: 12 tramos, de beige a rojo

SALIDA = f'{R}/figuras_informe'
os.makedirs(SALIDA, exist_ok=True)
EQ = ['CR009', 'CR010', 'CR011']
ORDEN = ['CM', 'PI', 'PDF', 'PEL', 'T1', 'T2', 'T5', 'T7', 'T8', 'T9', 'V1', 'V2', 'V3', 'V4']


def coma(v, d=2):
    """Número con coma decimal y signo menos tipográfico."""
    return f'{v:.{d}f}'.replace('.', ',').replace('-', '−')


COMA = FuncFormatter(lambda v, _: f'{v:g}'.replace('.', ',').replace('-', '−'))


def texto_sobre(color):
    """Blanco sobre colores oscuros y negro sobre colores claros."""
    r, g, b = to_rgb(color)
    return 'white' if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5 else 'black'


def leer(eq, nombre, **kw):
    """Lee un archivo del paso 08 desde la carpeta del equipo."""
    carpeta = f'{R}/{eq}' if os.path.isdir(f'{R}/{eq}') else R
    return pd.read_csv(f'{carpeta}/{nombre}', **kw)


def guardar(fig, nombre):
    fig.savefig(f'{SALIDA}/{nombre}', dpi=300, bbox_inches='tight', facecolor='white')
    print('Guardada en figuras_informe:', nombre)


# ============================== Celda 2: Figura 6.1, AUC de detección con IC 95 %
MET = [('Autoencoder', AZUL), ('PCA, SPE', NARANJO), ('z de las medias', VERDE)]
auc = {eq: leer(eq, '08_auc.csv') for eq in EQ}
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.75), sharey=True)
ancho = 0.26
for ax, (conj, titulo) in zip(axs, [('val', 'Validación'), ('test', 'Prueba')]):
    for j, (metodo, color) in enumerate(MET):
        x = np.arange(3) + (j - 1) * ancho
        f = [auc[eq][(auc[eq].conjunto == conj) & (auc[eq].metodo == metodo)].iloc[0] for eq in EQ]
        valor = np.array([r.auc for r in f])
        err = np.array([[r.auc - r.ic_inf for r in f], [r.ic_sup - r.auc for r in f]])
        ax.bar(x, valor - 0.5, ancho * 0.92, bottom=0.5, color=color, label=metodo,
               yerr=err, capsize=2.5, error_kw={'elinewidth': 0.8, 'capthick': 0.8})
        for xi, v in zip(x, valor):
            ax.text(xi, 0.51, coma(v, 3), ha='center', va='bottom', fontsize=6.5, rotation=90,
                    color=texto_sobre(color))
    ax.set_xticks(range(3)); ax.set_xticklabels(EQ); ax.set_title(titulo)
    ax.grid(True, axis='y')
axs[0].set_ylim(0.5, 1.0); axs[0].yaxis.set_major_formatter(COMA); axs[0].set_ylabel('AUC de detección')
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.legend(*axs[0].get_legend_handles_labels(), loc='lower center', ncol=3)
guardar(fig, 'fig_6_1_auc.png'); plt.show()

# ============================== Celda 3: Figura 6.2, aporte de cada variable (Δ %)
filas, nombres = [], []
for eq in EQ:
    dl = leer(eq, '08_delta_variables.csv')
    for conj, nom in (('val', 'validación'), ('test', 'prueba')):
        filas.append(dl[dl.conjunto == conj].set_index('variable').loc[ORDEN, 'pct_delta'])
        nombres.append(f'{eq} · {nom}')
M = pd.DataFrame(filas, index=nombres)
fig, ax = plt.subplots(figsize=(6.6, 2.5))
sns.heatmap(M, annot=M.round(0).astype(int).to_numpy(), fmt='d', cmap=MAPA_SEC, vmin=0, vmax=60,
            linewidths=0.5, linecolor='white', ax=ax, annot_kws={'fontsize': 7},
            cbar_kws={'ticks': range(0, 61, 10)})
ax.set_title('Aporte de cada variable al aumento del error (Δ %)')
ax.set_xticklabels(ORDEN, rotation=0); ax.set_yticklabels(nombres, rotation=0)
for y in (2, 4):
    ax.axhline(y, color='white', linewidth=2.5)
ax.set_xlabel(''); ax.set_ylabel('')
guardar(fig, 'fig_6_2_delta_variables.png'); plt.show()

# ============================== Celda 4: Figura 6.3, CR009 semana a semana
s = leer('CR009', '08_semanal.csv', parse_dates=['semana'])
s = s[s.n_sin_alarma >= 20].copy()                 # solo semanas con al menos 20 ventanas sin alarma
s['x'] = s.semana + pd.Timedelta(days=3)
ini_val = s.loc[s.conjunto == 'val', 'semana'].min()
ini_test = s.loc[s.conjunto == 'test', 'semana'].min()
fin = s.semana.max() + pd.Timedelta(days=7)
hueco = (pd.Timestamp('2022-12-27'), pd.Timestamp('2023-02-06'))   # sin datos: falla del sensor T8


def linea(ax, col, color, etiqueta):
    t = s[['x', col]].dropna()
    tramo = (t.x.diff() > pd.Timedelta(days=15)).cumsum()     # no une semanas separadas por un hueco
    for k, (_, g) in enumerate(t.groupby(tramo)):
        ax.plot(g.x, g[col], color=color, linewidth=1.0, marker='.', markersize=4,
                label=etiqueta if k == 0 else None)


fig, axs = plt.subplots(3, 1, figsize=(6.6, 4.75), sharex=True, gridspec_kw={'height_ratios': [1.25, 0.85, 1.0]})
for ax in axs:
    ax.grid(True)
    ax.axvline(ini_val, color='black', linestyle='--', linewidth=0.9)
    ax.axvline(ini_test, color='black', linestyle='--', linewidth=0.9)
    ax.axvspan(*hueco, facecolor='white', edgecolor='0.6', hatch='///', linewidth=0, zorder=1)
a, b, c = axs
linea(a, 'PDF', AZUL, 'PDF')
linea(a, 'PEL', NARANJO, 'PEL')
a.set_ylim(0, 400); a.set_ylabel('Presión (kPa)')
a.set_title('(a) Presiones del circuito de aceite')
a.legend(loc='upper left', ncol=2)
for x0, txt in ((s.semana.min() + pd.Timedelta(days=150), 'Entrenamiento'), (ini_val, 'Validación'),
                (ini_test, 'Prueba')):
    a.text(x0 + pd.Timedelta(days=5), 385, txt, fontsize=7.5, va='top')
a.text(hueco[0] + (hueco[1] - hueco[0]) / 2, 70, 'Sin datos\n(falla de T8)', fontsize=7, ha='center',
       va='bottom', bbox=dict(facecolor='white', edgecolor='0.6', pad=1.5), zorder=3)
linea(b, 'V1', AZUL, 'V1')
b.set_ylim(4, 13.5); b.set_ylabel('Vibración (mm/s)'); b.yaxis.set_major_formatter(COMA)
b.set_title('(b) Vibración del anillo de ajuste (V1)')
m = s[s.conjunto != 'train']
c.bar(m.x, m.pct_sin_alarma_marcadas, width=5.2, color=AZUL, label='Ventanas sin alarma marcadas', zorder=2)
c.axhline(5, color='red', linestyle=':', linewidth=1.3, label='5 %: lo esperado según validación')
c.set_ylim(0, 108); c.set_ylabel('Porcentaje')
c.set_title('(c) Ventanas sin alarma marcadas por el autoencoder')
c.legend(loc='upper left')
MESES = ['ene.', 'feb.', 'mar.', 'abr.', 'may.', 'jun.', 'jul.', 'ago.', 'sep.', 'oct.', 'nov.', 'dic.']
tk = pd.date_range('2021-09-01', '2023-04-01', freq='3MS')
c.set_xticks(tk); c.set_xticklabels([f'{MESES[t.month - 1]} {t.year}' for t in tk])
c.set_xlim(s.semana.min() - pd.Timedelta(days=6), fin)
fig.tight_layout()
guardar(fig, 'fig_6_3_cr009_tiempo.png'); plt.show()

# ============================== Celda 5: Figuras B.1 a B.3, matriz de correlación de cada equipo
for k, eq in enumerate(EQ, 1):
    cm = leer(eq, '08_correlacion.csv', index_col=0).loc[ORDEN, ORDEN]
    texto = cm.apply(lambda col: col.map(lambda v: coma(0.0 if abs(v) < 0.005 else v))).to_numpy()
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    sns.heatmap(cm, annot=texto, fmt='', cmap=MAPA_CORR, vmin=-1, vmax=1, linewidths=0.5,
                linecolor='white', ax=ax, annot_kws={'fontsize': 6},
                cbar_kws={'ticks': np.arange(-1, 1.01, 0.25), 'format': FuncFormatter(lambda v, _: coma(v))})
    ax.set_title(f'Spearman, {eq}', fontsize=12)
    ax.set_xticklabels(ORDEN, rotation=90); ax.set_yticklabels(ORDEN, rotation=0)
    ax.set_xlabel(''); ax.set_ylabel('')
    guardar(fig, f'fig_B{k}_correlacion_{eq}.png'); plt.show()

# ============================== Celda 6: Figura D.1, error por nivel de anomalía (prueba)
NIV = ['Sin alarma', 'Leve', 'Media', 'Grave']
fig, axs = plt.subplots(1, 3, figsize=(6.6, 3.1), sharey=True)
for ax, eq in zip(axs, EQ):
    n = leer(eq, '08_error_niveles.csv')
    n = n[n.conjunto == 'test'].set_index('nivel').loc[NIV]
    cajas = [{'label': et, 'med': r.p50, 'q1': r.p25, 'q3': r.p75, 'whislo': r.p05, 'whishi': r.p95,
              'fliers': []} for et, r in zip(['Sin\nalarma', 'Leve', 'Media', 'Grave'], n.itertuples())]
    ax.bxp(cajas, widths=0.5)
    for i, r in enumerate(n.itertuples(), 1):
        ax.text(i, r.p95 * 1.3, f'{r.pct_marcadas:.0f} %', ha='center', va='bottom', fontsize=7.5)
    ax.axhline(n.umbral_p95.iloc[0], color='red', linestyle=':', linewidth=1.3, label='Umbral P95')
    ax.set_yscale('log'); ax.set_ylim(0.003, 15)
    ax.yaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10])); ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(
        lambda v, _: {0.01: '0,01', 0.1: '0,1', 1: '1', 10: '10'}.get(round(v, 2), '')))
    ax.grid(True, axis='y')
    ax.set_title(eq)
axs[0].set_ylabel('Error de reconstrucción')
axs[0].legend(loc='upper left')
fig.suptitle('Error de reconstrucción por nivel de anomalía (prueba)')
fig.tight_layout()
guardar(fig, 'fig_D1_error_niveles.png'); plt.show()

# ============================== Celda 7 (opcional): Figuras B.4 a B.6, histogramas de las variables
# Lee los datos limpios del paso 01 (tarda cerca de 1 min por equipo).
UNIDAD = {'CM': 'Corriente (%)', 'PI': 'Nivel (%)', 'PDF': 'Presión (kPa)', 'PEL': 'Presión (kPa)',
          'T1': '°C', 'T2': '°C', 'T5': '°C', 'T7': '°C', 'T8': '°C', 'T9': '°C',
          'V1': 'mm/s', 'V2': 'mm/s', 'V3': 'mm/s', 'V4': 'mm/s'}


def bordes(x, n=100):
    """Intervalos de ancho múltiplo de la resolución del registro: evita los picos de peineta."""
    lo, hi = float(x.min()), float(x.max())
    ancho = (hi - lo) / n
    vc = pd.Series(x).value_counts()
    vc = vc[vc >= max(5, 1e-5 * len(x))].head(200)                # valores que se repiten
    d = np.round(np.diff(np.sort(vc.index.to_numpy(dtype='float64'))), 4)
    d = pd.Series(d[d > 0]).value_counts()
    if ancho <= 0 or d.sum() < 10 or d.iloc[0] < 0.5 * d.sum():
        return n                                                   # sin resolución clara: 100 intervalos
    q = d.index[0]                                                 # resolución del registro
    ancho = np.ceil(ancho / q - 1e-9) * q
    g0 = float(vc.index[0])                                        # un valor de la grilla
    inicio = g0 - q / 2 - np.ceil((g0 - q / 2 - lo) / ancho) * ancho
    return np.arange(inicio, hi + 1.5 * ancho, ancho)

for k, eq in enumerate(EQ, 4):
    ruta = f'{R}/{eq}/{eq}_limpio.csv'
    cab = pd.read_csv(ruta, nrows=0).columns
    col_t = 'timestamp' if 'timestamp' in cab else 'Time'
    vs = [v for v in ORDEN if v in cab]
    d = pd.read_csv(ruta, usecols=[col_t] + vs, dtype={col_t: str, **{v: 'float32' for v in vs}})
    a0, a1 = d[col_t].min()[:4], d[col_t].max()[:4]
    periodo = a0 if a0 == a1 else f'{a0} a {a1}'
    filas_fig = int(np.ceil(len(vs) / 3))
    fig, axs = plt.subplots(filas_fig, 3, figsize=(6.6, 1.75 * filas_fig))
    for ax, v in zip(axs.flat, vs):
        x = d[v].dropna().to_numpy()
        ax.hist(x, bins=bordes(x), weights=np.full(len(x), 100 / len(x)), color=AZUL)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.45)                       # espacio para el texto sobre las barras
        med = np.median(x)
        ax.axvline(med, color='red', linestyle=':', linewidth=1.2)
        izq = med > np.mean(ax.get_xlim())                             # el texto va al lado contrario de la mediana
        ax.text(0.03 if izq else 0.97, 0.95, f'x\u0304 = {coma(x.mean(), 3)}\nσ = {coma(x.std(), 2)}',
                transform=ax.transAxes, ha='left' if izq else 'right', va='top', fontsize=7.5)
        ax.set_title(v); ax.set_xlabel(UNIDAD[v]); ax.set_ylabel('Porcentaje')
        ax.xaxis.set_major_formatter(COMA); ax.yaxis.set_major_formatter(COMA)
    for ax in axs.flat[len(vs):]:
        ax.remove()
    fig.suptitle(f'Histogramas de variables para {eq}, {periodo}')
    fig.tight_layout()
    guardar(fig, f'fig_B{k}_histogramas_{eq}.png'); plt.show()
    del d
