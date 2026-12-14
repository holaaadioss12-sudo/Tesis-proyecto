# -*- coding: utf-8 -*-
"""
=============================================================================
PASO 08b — FIGURAS DEL INFORME (estilo de Colab: matplotlib + seaborn)
=============================================================================
Lee los resúmenes del paso 08 (08_*.csv de cada equipo) y guarda en
tesis_chancadores/figuras_informe las Figuras 6.1 a 6.3, B.1 a B.3 y D.1.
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
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, FixedLocator, NullLocator

# Paleta: no hace falta escribir colores. Elige una paleta ya hecha por su nombre;
# para probar otra, cambia el nombre y vuelve a correr las celdas.
import matplotlib.colors as mcolors
PALETA = 'tab10'          # la predeterminada de Colab. Otras: 'deep', 'muted', 'pastel', 'dark', 'colorblind', 'Set2', 'Dark2'
MAPA_CORR = 'coolwarm'    # la de tu matriz original. Otras: 'RdBu_r', 'vlag', 'PuOr_r', 'BrBG'
MAPA_CALOR = 'Blues'      # para el aporte de cada variable y los niveles. Otras: 'Greys', 'Purples', 'Oranges', 'Reds', 'rocket_r'

colores = sns.color_palette(PALETA)
COLOR_AE, COLOR_PCA, COLOR_Z = colores[0], colores[1], colores[2]
COLOR_PDF, COLOR_PEL, COLOR_V1 = colores[3], colores[4], colores[5]
COLOR_REF = 'black'
NIVELES = sns.color_palette(MAPA_CALOR, 4)          # sin alarma, leve, media, grave (de claro a oscuro)
MAPA_SEC, MAPA_DIV = MAPA_CALOR, MAPA_CORR


def texto_sobre(color):
    """Blanco sobre colores oscuros y negro sobre colores claros."""
    r, g, b = mcolors.to_rgb(color)
    return 'white' if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5 else 'black'


def textos_legibles(ax):
    """En los mapas de calor, texto blanco en celdas oscuras y oscuro en celdas claras."""
    for t, c in zip(ax.texts, ax.collections[0].get_facecolors()):
        t.set_color('white' if 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2] < 0.5 else '#1a1a1a')


SALIDA = f'{R}/figuras_informe'
os.makedirs(SALIDA, exist_ok=True)
EQ = ['CR009', 'CR010', 'CR011']
ORDEN = ['CM', 'PI', 'PDF', 'PEL', 'T1', 'T2', 'T5', 'T7', 'T8', 'T9', 'V1', 'V2', 'V3', 'V4']

plt.rcdefaults()
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9, 'legend.fontsize': 8,
                     'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.grid': True, 'grid.alpha': 0.35,
                     'axes.axisbelow': True})


def coma(v, d=2):
    """Número con coma decimal y signo menos tipográfico."""
    return f'{v:.{d}f}'.replace('.', ',').replace('-', '−')


COMA = FuncFormatter(lambda v, _: f'{v:g}'.replace('.', ',').replace('-', '−'))


def leer(eq, nombre, **kw):
    """Lee un archivo del paso 08 desde la carpeta del equipo."""
    carpeta = f'{R}/{eq}' if os.path.isdir(f'{R}/{eq}') else R
    return pd.read_csv(f'{carpeta}/{nombre}', **kw)


def guardar(fig, nombre):
    fig.savefig(f'{SALIDA}/{nombre}', dpi=300, bbox_inches='tight', facecolor='white')
    print('Guardada en figuras_informe:', nombre)


# ============================== Celda 2: Figura 6.1, AUC de detección con IC 95 %
MET = [('Autoencoder', COLOR_AE), ('PCA, SPE', COLOR_PCA), ('z de las medias', COLOR_Z)]
auc = {eq: leer(eq, '08_auc.csv') for eq in EQ}
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.75), sharey=True)
ancho = 0.26
for ax, (conj, titulo) in zip(axs, [('val', 'Validación'), ('test', 'Prueba')]):
    for j, (metodo, color) in enumerate(MET):
        x = np.arange(3) + (j - 1) * ancho
        f = [auc[eq][(auc[eq].conjunto == conj) & (auc[eq].metodo == metodo)].iloc[0] for eq in EQ]
        valor = np.array([r.auc for r in f])
        err = np.array([[r.auc - r.ic_inf for r in f], [r.ic_sup - r.auc for r in f]])
        ax.bar(x, valor - 0.5, ancho * 0.95, bottom=0.5, color=color, edgecolor='black', linewidth=0.5,
               label=metodo, yerr=err, capsize=2.5, error_kw={'elinewidth': 0.8, 'capthick': 0.8})
        for xi, v in zip(x, valor):
            ax.text(xi, 0.512, coma(v, 3), ha='center', va='bottom', fontsize=6.6, rotation=90,
                    color=texto_sobre(color), fontweight='bold')
    ax.set_xticks(range(3)); ax.set_xticklabels(EQ); ax.set_title(titulo)
    ax.grid(axis='x', visible=False)
axs[0].set_ylim(0.5, 1.0); axs[0].yaxis.set_major_formatter(COMA); axs[0].set_ylabel('AUC de detección')
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.legend(*axs[0].get_legend_handles_labels(), loc='upper center', ncol=3, bbox_to_anchor=(0.53, 1.0))
guardar(fig, 'fig_6_1_auc.png'); plt.show()

# ============================== Celda 3: Figura 6.2, aporte de cada variable (Δ %)
filas, nombres = [], []
for eq in EQ:
    dl = leer(eq, '08_delta_variables.csv')
    for conj, nom in (('val', 'validación'), ('test', 'prueba')):
        filas.append(dl[dl.conjunto == conj].set_index('variable').loc[ORDEN, 'pct_delta'])
        nombres.append(f'{eq} · {nom}')
M = pd.DataFrame(filas, index=nombres)
fig, ax = plt.subplots(figsize=(6.6, 2.45))
sns.heatmap(M, annot=M.round(0).astype(int).to_numpy(), fmt='d', cmap=MAPA_SEC, vmin=0, vmax=55,
            linewidths=0.5, linecolor='white', ax=ax, annot_kws={'fontsize': 7.5},
            cbar_kws={'label': 'Δ % del aumento del error', 'shrink': 0.9})
textos_legibles(ax)
ax.set_title('Aporte de cada variable al aumento del error en las ventanas con alarma (%)', pad=8)
ax.tick_params(axis='both', length=0)
ax.set_xticklabels(ORDEN, rotation=0); ax.set_yticklabels(nombres, rotation=0)
for y in (2, 4):
    ax.axhline(y, color='white', linewidth=2.5)
ax.grid(False); ax.set_xlabel(''); ax.set_ylabel('')
guardar(fig, 'fig_6_2_delta_variables.png'); plt.show()

# ============================== Celda 4: Figura 6.3, CR009 semana a semana
s = leer('CR009', '08_semanal.csv', parse_dates=['semana'])
s = s[s.n_sin_alarma >= 20].copy()                 # solo semanas con al menos 20 ventanas sin alarma
s['x'] = s.semana + pd.Timedelta(days=3)
ini_val = s.loc[s.conjunto == 'val', 'semana'].min()
ini_test = s.loc[s.conjunto == 'test', 'semana'].min()
fin = s.semana.max() + pd.Timedelta(days=7)
hueco = (pd.Timestamp('2022-12-27'), pd.Timestamp('2023-02-06'))   # sin datos: falla del sensor T8


def linea(ax, col, color, etiqueta, marcador='o'):
    t = s[['x', col]].dropna()
    tramo = (t.x.diff() > pd.Timedelta(days=15)).cumsum()     # no une semanas separadas por un hueco
    for k, (_, g) in enumerate(t.groupby(tramo)):
        ax.plot(g.x, g[col], color=color, linewidth=1.3, marker=marcador, markersize=2.6,
                label=etiqueta if k == 0 else None)


fig, axs = plt.subplots(3, 1, figsize=(6.6, 4.8), sharex=True, gridspec_kw={'height_ratios': [1.25, 0.85, 1.0]})
for ax in axs:
    ax.axvspan(ini_val, ini_test, color='0.95', zorder=0)
    ax.axvspan(ini_test, fin, color='0.89', zorder=0)
    ax.axvspan(*hueco, facecolor='white', edgecolor='0.6', hatch='///', linewidth=0, zorder=0)
a, b, c = axs
linea(a, 'PDF', COLOR_PDF, 'PDF: caída de presión en el filtro')
linea(a, 'PEL', COLOR_PEL, 'PEL: presión de entrada del aceite', 's')
a.set_ylim(0, 340); a.set_ylabel('kPa')
a.set_title('(a) Presiones del circuito de aceite', loc='left', fontsize=9)
a.legend(loc='upper left', ncol=2, framealpha=0.95)
for x0, txt in ((s.semana.min() + pd.Timedelta(days=30), 'Entrenamiento'), (ini_val, 'Validación'),
                (ini_test, 'Prueba')):
    a.text(x0 + pd.Timedelta(days=4), 6, txt, fontsize=7.2, color='0.3', va='bottom')
a.text(hueco[0] + (hueco[1] - hueco[0]) / 2, 70, 'Sin datos\n(falla de T8)', fontsize=6.8, ha='center',
       va='bottom', color='0.25', bbox=dict(facecolor='white', edgecolor='0.6', pad=1.5))
linea(b, 'V1', COLOR_V1, 'V1')
b.set_ylim(4, 13.5); b.set_ylabel('mm/s'); b.yaxis.set_major_formatter(COMA)
b.set_title('(b) Vibración del anillo de ajuste (V1)', loc='left', fontsize=9)
m = s[s.conjunto != 'train']
c.bar(m.x, m.pct_sin_alarma_marcadas, width=5.2, color=COLOR_AE, edgecolor='black', linewidth=0.4,
      label='Ventanas sin alarma marcadas por el autoencoder')
c.axhline(5, color=COLOR_REF, linestyle='--', linewidth=1.1, label='5 %: lo esperado según validación')
c.set_ylim(0, 108); c.set_ylabel('%')
c.set_title('(c) Ventanas sin alarma marcadas por el autoencoder', loc='left', fontsize=9)
c.legend(loc='upper left', framealpha=0.95)
MESES = ['ene.', 'feb.', 'mar.', 'abr.', 'may.', 'jun.', 'jul.', 'ago.', 'sep.', 'oct.', 'nov.', 'dic.']
tk = pd.date_range('2021-09-01', '2023-04-01', freq='3MS')
c.set_xticks(tk); c.set_xticklabels([f'{MESES[t.month - 1]} {t.year}' for t in tk])
c.set_xlim(s.semana.min() - pd.Timedelta(days=6), fin)
fig.tight_layout()
guardar(fig, 'fig_6_3_cr009_tiempo.png'); plt.show()

# ============================== Celda 5: Figuras B.1 a B.3, matriz de correlación de cada equipo
for k, eq in enumerate(EQ, 1):
    cm = leer(eq, '08_correlacion.csv', index_col=0).loc[ORDEN, ORDEN]
    texto = cm.map(lambda v: coma(0.0 if abs(v) < 0.005 else v)).to_numpy()
    fig, ax = plt.subplots(figsize=(7.2, 5.9))
    sns.heatmap(cm, annot=texto, fmt='', cmap=MAPA_DIV, vmin=-1, vmax=1, center=0, linewidths=0.5,
                linecolor='white', square=True, ax=ax, annot_kws={'fontsize': 6.8},
                cbar_kws={'shrink': 0.8, 'format': COMA})
    textos_legibles(ax)
    ax.set_title(f'Matriz de correlación de Spearman — {eq}', pad=8)
    ax.tick_params(axis='both', length=0)
    ax.set_xticklabels(ORDEN, rotation=0); ax.set_yticklabels(ORDEN, rotation=0)
    ax.grid(False); ax.set_xlabel(''); ax.set_ylabel('')
    guardar(fig, f'fig_B{k}_correlacion_{eq}.png'); plt.show()

# ============================== Celda 6: Figura D.1, error por nivel de anomalía (prueba)
NIV = ['Sin alarma', 'Leve', 'Media', 'Grave']
fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.9), sharey=True)
for ax, eq in zip(axs, EQ):
    n = leer(eq, '08_error_niveles.csv')
    n = n[n.conjunto == 'test'].set_index('nivel').loc[NIV]
    cajas = [{'label': et, 'med': r.p50, 'q1': r.p25, 'q3': r.p75, 'whislo': r.p05, 'whishi': r.p95,
              'fliers': []} for et, r in zip(['Sin\nalarma', 'Leve', 'Media', 'Grave'], n.itertuples())]
    bp = ax.bxp(cajas, patch_artist=True, widths=0.55, medianprops={'color': 'black', 'linewidth': 1.2},
                boxprops={'linewidth': 0.7}, whiskerprops={'linewidth': 0.8}, capprops={'linewidth': 0.8})
    for caja, color in zip(bp['boxes'], NIVELES):
        caja.set_facecolor(color)
    for i, r in enumerate(n.itertuples(), 1):
        ax.text(i, r.p95 * 1.3, f'{r.pct_marcadas:.0f} %', ha='center', va='bottom', fontsize=7)
    ax.axhline(n.umbral_p95.iloc[0], color=COLOR_REF, linestyle='--', linewidth=1.1)
    ax.set_yscale('log'); ax.set_ylim(0.003, 15)
    ax.yaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10])); ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(
        lambda v, _: {0.01: '0,01', 0.1: '0,1', 1: '1', 10: '10'}.get(round(v, 2), '')))
    ax.set_title(eq)
axs[0].set_ylabel('Error de reconstrucción')
axs[0].legend(handles=[Line2D([], [], color=COLOR_REF, linestyle='--', linewidth=1.1)], labels=['Umbral P95'],
              loc='upper left', framealpha=0.95)
fig.tight_layout()
guardar(fig, 'fig_D1_error_niveles.png'); plt.show()
