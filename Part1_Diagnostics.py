"""
Part 1: Data QC & Surveillance Diagnostics

Objective: QC audit of the daily production record, then rule based surveillance
           diagnostics (oil rate / WC / GOR / pressure / choke) following the
           diagnostics table in the PDA workflow:
                Oil down + Pressure down  -> normal depletion
                Oil down + Water up       -> water breakthrough
                Oil down + GOR up         -> gas coning
                Oil up   + Water down     -> intervention response
                
Units:  Volve volumes are Sm3 (not bbl). GOR is Sm3/Sm3 (x 5.615 = scf/STB).
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

warnings.filterwarnings('ignore')


# ======= CONFIG =======

try:
     HERE = Path(__file__).resolve().parent
except NameError:
     HERE = Path.cwd()
     

ap = argparse.ArgumentParser()
ap.add_argument('--input',  default=str(HERE / 'Volve_production_data.xlsx'))
ap.add_argument('--outdir', default=str(HERE))
ap.add_argument('--well',  default='15/9-F-12')
args, _ = ap.parse_known_args()
INPUT_FILE, OUTPUT_DIR = Path(args.input), Path(args.outdir)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

WELL           = args.well
TAG            = '' if WELL == '15/9-F-12' else '_' + WELL.split('-', 1)[1].replace(' ', '')
MIN_HRS        = 2
MAX_HRS        = 24
ROLL           = '30D'
WIN            = 90
D_OIL          = 0.10
D_WC           = 0.05
D_GOR          = 0.10
HAMPEL_K       = 4.0
GAP_DAYS       = 30
GIF_FRAMES     = 64
GIF_FPS        = 6

# ------- color setting -------
BG_COLOR, PANEL_COLOR, TEXT_COLOR, GRID_COLOR = '#0D1117', '#161B22', '#E6EDF3', '#4A5568'
ACCENT = {
     'oil':         '#3DCD6F',
     'water':       '#4FA3FF',
     'gas':         '#FFA500',
     'pressure':    '#FF2FB0',
     'choke':       '#FFE600',
     'raw':         '#6B7686',
     'flag':        '#FF4D4D',
}
STATE_COLOR = {
     'Oil down / Water up':   '#4FA3FF',
     'Oil down / GOR up':     '#FFA500',
     'Oil up / Water down':   '#3DCD6F',
     'Oil down only':         '#9CA5AF',
     'Stable':                None,     
}

plt.rcParams.update({
     'figure.facecolor': BG_COLOR, 'axes.facecolor': PANEL_COLOR,
     'axes.edgecolor': GRID_COLOR, 'axes.labelcolor': TEXT_COLOR,
     'text.color': TEXT_COLOR, 'xtick.color': TEXT_COLOR, 'ytick.color': TEXT_COLOR,
     'grid.color': GRID_COLOR, 'legend.facecolor': PANEL_COLOR,
     'legend.edgecolor': GRID_COLOR, 'legend.labelcolor': TEXT_COLOR,
     'savefig.facecolor': BG_COLOR, 'font.size': 9
})



#    ======= STEP 1 =======
#    Load & Filter (single well, full history)
#    ======================

df = pd.read_excel(INPUT_FILE, sheet_name='Daily Production Data')
raw = (df[df['NPD_WELL_BORE_NAME'] == WELL]
       .sort_values('DATEPRD').set_index('DATEPRD').copy())

print(f"[Step 1] {WELL}: {len(raw)} rows | {raw.index.min().date()} -> {raw.index.max().date()}")
print(f"          WELL_TYPE={raw['WELL_TYPE'].unique()}, FLOW_KIND={raw['FLOW_KIND'].unique()}, "
      f"choke unit={raw['AVG_CHOKE_UOM'].unique()}")




#    ======= STEP 2 =======
#    QC - Flag any problem detected
#    ======================

cal = pd.date_range(raw.index.min(), raw.index.max(), freq='D')
qc = raw.reindex(cal)
qc['missing_date'] = qc['ON_STREAM_HRS'].isna()

hrs = qc['ON_STREAM_HRS']
qc['shut_in']            = hrs == 0
qc['partial_lt_min']     = (hrs > 0) & (hrs < MIN_HRS)
qc['hrs_gt_24']          = hrs > MAX_HRS
qc['neg_volume']         = (qc[['BORE_OIL_VOL', 'BORE_GAS_VOL', 'BORE_WAT_VOL']] < 0).any(axis=1)
qc['oil_zero_on']        = (qc['BORE_OIL_VOL'] == 0) & (hrs > 0)
# Volve gauges report 0 (not NaN) when dead -> placeholder zeros, not real pressures
qc['bhp_placeholder']    = (qc['AVG_DOWNHOLE_PRESSURE'] == 0) & (hrs > 0)
qc['bhp_nan']            = qc['AVG_DOWNHOLE_PRESSURE'].isna() & ~qc['missing_date']
qc['choke_nan']          = qc['AVG_CHOKE_SIZE_P'].isna() & ~qc['missing_date']

audit = {
     'Calendar days in record'                    : len(qc),
     'Missing dates (no row at all)'              : qc['missing_date'].sum(),
     'Shut-in days (ON_STREAM_HRS = 0)'           : qc['shut_in'].sum(),
     f'Partial days (0 < hrs < {MIN_HRS})'        : qc['partial_lt_min'].sum(),
     f'ON_STREAM_HRS > {MAX_HRS} (clipped)'       : qc['hrs_gt_24'].sum(),
     'Negative volumes'                           : qc['neg_volume'].sum(),
     'Oil = 0 while on stream'                    : qc['oil_zero_on'].sum(),
     'BHP = 0 placeholder while on stream'        : qc['bhp_placeholder'].sum(),
     'BH missing (NaN)'                           : qc['bhp_nan'].sum(),
     'Choke missing (NaN)'                        : qc['choke_nan'].sum(),
}
print("\n[Step 2] QC audit")
for k, v in audit.items():
     print(f"  {k:<44s}{int(v):>6d}")
     
     
     
#    ======= STEP 3 =======
#    Clean & derive surveillance quantities
#    ======================

valid = ((hrs > MIN_HRS) & (qc['BORE_OIL_VOL'] > 0) & ~qc['neg_volume'])
p = qc[valid].copy()
h = p['ON_STREAM_HRS'].clip(upper=MAX_HRS)

p['q_o'] = p['BORE_OIL_VOL'] / h * 24
p['q_w'] = p['BORE_WAT_VOL'] / h * 24
p['q_g'] = p['BORE_GAS_VOL'] / h * 24
p['WC']  = p['BORE_WAT_VOL'] / (p['BORE_OIL_VOL'] + p['BORE_WAT_VOL'])
p['WOR'] = p['BORE_WAT_VOL'] / p['BORE_OIL_VOL']
p['GOR'] = p['BORE_GAS_VOL'] / p['BORE_OIL_VOL']
p['Np'] = qc.loc[qc['BORE_OIL_VOL'].notna() & ~qc['neg_volume'], 'BORE_OIL_VOL'].cumsum().reindex(p.index)
p['BHP'] = p['AVG_DOWNHOLE_PRESSURE'].where(p['AVG_DOWNHOLE_PRESSURE'] > 0)
p['WHP'] = p['AVG_WHP_P']
p['CHK'] = p['AVG_CHOKE_SIZE_P']


# Hampel outlier filter (robust: rolling median +/- k*1.486 * MAD)
def hampel(s, win=15, k=HAMPEL_K):
     med       = s.rolling(win, center=True, min_periods=5).median()
     mad       = (s - med).abs().rolling(win, center=True, min_periods=5).median()
     sigma     = 1.4826 * mad.clip(lower=s.abs().median() * 0.01)
     return (s - med).abs() > k * sigma

p['out_GOR']   = hampel(p['GOR'])
p['out_WC']    = hampel(p['WC'])
p['out_qo']    = hampel(np.log(p['q_o']))
p['out_BHP']   = hampel(p['BHP'].dropna()).reindex(p.index).fillna(False)
n_out          = p[['out_GOR', 'out_WC', 'out_qo']].sum()
gor_out        = p[p['out_GOR']]
partial_share  = (gor_out['ON_STREAM_HRS'] < 24).mean() * 100 if len(gor_out) else np.nan

print(f"\n[Step 3] Valid producing days: {len(p)} ({len(p)/len(qc)*100:.1f} % of calendar), "
      f"uptime on valid days = {p['ON_STREAM_HRS'].clip(upper=24).mean()/24*100:.1f} %")
print(f"       Hampel outliers: GOR={n_out['out_GOR']}, WC={n_out['out_WC']}, q_o={n_out['out_qo']}, "
      f"BHP={int(p['out_BHP'].sum())} (BHP < 150 bar on {int((p['BHP'] < 150).sum())} days)")
print(f"       GOR outliers on partial-uptime days (<24 h): {partial_share:.0f} %")
print(f"       BHP valid on {p['BHP'].notna().sum()} days, last = "
      f"{p['BHP'].dropna().index.max().date()}")


# Smoothed trends (time-base rolling median, robust to the outliers above)
sm = p[['q_o', 'q_w', 'WC', 'WOR', 'GOR', 'BHP', 'WHP', 'CHK']].rolling(ROLL, center=True, min_periods=5).median()



#    ======= STEP 4 =======
#    Event detection (all derived from the data)
#    ======================

events = []         # (date, panel, label)

t_peak = sm['q_o'].idxmax()
events.append((t_peak, 'oil', f"Peak ~{sm['q_o'].max():.0f} Sm3/d"))

def first_where(mask):
     return mask.index[mask.values][0] if mask.any() else None

t_wc = first_where(sm['WC'] > 0.05)
if t_wc is not None:
     events.append((t_wc, 'wc', 'WC > 5 %: breakthrough'))
     
     
t_bhp = p['BHP'].dropna().index.max()
if t_bhp < p.index.max() - pd.Timedelta(days=90):      # gauge stops well before the end record
     events.append((t_bhp, 'pres', 'BHP gauge dead'))    
     
     
t_chk = first_where(sm['CHK'] >= 90)
if t_chk is not None:
     events.append((t_chk, 'pres', 'Choke >= 90 %: no surface lever left'))
     
     
# shut in gaps: compare 60d before vs. 60d after for an intervention signature
print(f"\n[Step 4] Shut in gaps > {GAP_DAYS} days")
gap_rows = []
idx = p.index.to_series()
gaps = pd.DataFrame({'start': idx.shift(1), 'end':idx, 'days': idx.diff().dt.days}).dropna()
for _, g in gaps[gaps['days'] > GAP_DAYS].iterrows():
     before    = p.loc[g['start'] - pd.Timedelta(days=60):g['start']]
     after     = p.loc[g['end']:g['end'] + pd.Timedelta(days=60)]
     d_wc      = (after['WC'].median() - before['WC'].median()) * 100
     d_q       = (after['q_o'].median() / before['q_o'].median() - 1) * 100
     signature = abs(d_wc) > 15
     gap_rows.append((g['start'], g['end'], g['days'], d_wc, d_q, signature))
     print(f"  {g['start'].date()} -> {g['end'].date()} ({int(g['days'])} d): " 
           f"dWC = {d_wc:+.1f} pts, dQo = {d_q:+.0f} % "
           f"{'<-- INTERVENTION SIGNATURE' if signature else '(no change in behaviour)'}")
     if signature:
          events.append((g['end'], 'oil', f"After {int(g['days'])} d shut-in:\nWC {d_wc:+.0f} pts"))
          
          
# rule based state classification : current 90days window vs previous 90days window 
rows = []
for t in pd.date_range(p.index.min() + pd.Timedelta(days=2 * WIN), p.index.max(), freq='30D'):
     cur  = p.loc[t - pd.Timedelta(days=WIN):t]
     prev = p.loc[t - pd.Timedelta(days=2 * WIN):t - pd.Timedelta(days=WIN)]
     if len(cur) < 15 or len(prev) < 15:
          continue
     dq   = cur['q_o'].median() / prev['q_o'].median() - 1
     dwc  = cur['WC'].median() - prev['WC'].median()
     dgor = cur['GOR'].median() / prev['GOR'].median() - 1
     if   dq < -D_OIL and dwc > D_WC:   s = 'Oil down / Water up'
     elif dq < -D_OIL and dgor > D_GOR: s = 'Oil down / GOR up'
     elif dq >  D_OIL and dwc < -D_WC:  s = 'Oil up / Water down'
     elif dq < -D_OIL:                  s = 'Oil down only'
     else:                              s = 'Stable'
     rows.append((t, s, dq * 100, dwc * 100, dgor * 100))
state = pd.DataFrame(rows, columns=['t', 'state', 'dQo_%', 'dWC_pts', 'dGOR_%']).set_index('t')

print("\n[Step 4] Diagnostics state (90d vs. previous 90d), share of 30d steps:")
for s, n in state['state'].value_counts().items():
     print(f"  {s:<24s}{n:>4d}  ({n/len(state)*100:4.1f} %)")
     
     
# headline numbers on LI
wc_start  = sm['WC'].dropna().iloc[:30].median() * 100
wc_max    = sm['WC'].max() * 100
print(f"\n[Summary] WC {wc_start:.1f} % -> peak {wc_max:.1f} % | GOR median {p['GOR'].median():.0f} Sm3/Sm3 "
      f"(IQR {p['GOR'].quantile(.25):.0f}-{p['GOR'].quantile(.75):.0f}) | "
      f"Np = {p['Np'].max()/1E+6:.2f} MSm3")


# export the QC log
qc_cols = ['missing_date', 'shut_in', 'partial_lt_min', 'hrs_gt_24', 'neg_volume',
           'oil_zero_on', 'bhp_placeholder', 'bhp_nan', 'choke_nan']
qc_log = qc[qc_cols].copy()
qc_log['outlier_GOR']    = p['out_GOR'].reindex(qc_log.index).fillna(False)
qc_log['outlier_WC']     = p['out_WC'].reindex(qc_log.index).fillna(False)
qc_log['outlier_qo']     = p['out_qo'].reindex(qc_log.index).fillna(False)
qc_log['outlier_BHP']    = p['out_BHP'].reindex(qc_log.index).fillna(False)
qc_log[qc_log.any(axis=1)].to_csv(OUTPUT_DIR / f'PDA_01_QC_log{TAG}.csv', index_label='DATE')



#    ======= STEP 5 =======
#    Dashboard figure - for both PNG *& GIF
#    ======================

t0, t1 = p.index.min(), p.index.max()
fig, axs = plt.subplots(2, 2, figsize=(12, 7.2), dpi=80)
fig.subplots_adjust(left=0.07, right=0.93, top=0.85, bottom=0.15, hspace=0.40, wspace=0.22)
ax_q, ax_w, ax_g, ax_p = axs[0, 0], axs[0, 1], axs[1, 0], axs[1, 1]
ax_c = ax_p.twinx()
PANEL = {'oil': ax_q, 'wc': ax_w, 'gor': ax_g, 'pres': ax_c}

for a in (ax_q, ax_w, ax_g, ax_p):
     a.set_xlim(t0, t1)
     a.grid(True, ls='--', alpha=0.3)
PRESET = {'15/9-F-12': dict(q=(60, 12000), gor=(100, 270), pres=(0, 340))}
if WELL in PRESET:
     LIM = PRESET[WELL]
else:
     qlo = 10 ** np.floor(np.log10(p['q_o'].quantile(0.005)))
     qhi = 10 ** np.ceil(np.log10(p['q_o'].max() * 1.2))
     g1, g99 = p['GOR'].quantile(0.005), p['GOR'].quantile(0.995)
     pmax = np.nanmax([p['BHP'].max(), p['WHP'].max()])
     LIM = dict(q=(qlo, qhi), gor=(np.floor(g1 * 0.9 / 10) * 10, np.ceil(g99 * 1.1 / 10) * 10),
                pres=(0, np.ceil(pmax * 1.15 / 50) * 50))

ax_q.set_yscale('log'); ax_q.set_ylim(*LIM['q'])
ax_q.set_ylabel('Oil rate (Sm3/d)')
ax_q.set_title('Oil rate (24h normalized)', fontsize=10)

ax_w.set_ylim(0, 1.02); ax_w.set_ylabel('Water cut (fraction)')
ax_w.set_title('Water cut & WOR', fontsize=10)
ax_wor = ax_w.twinx(); ax_wor.set_yscale('log'); ax_wor.set_ylim(0.005, 200)
ax_wor.set_ylabel('WOR (Sm3/Sm3)')

ax_g.set_ylim(*LIM['gor']); ax_g.set_ylabel('GOR (Sm3/Sm3)')
ax_g.set_title('Gas oil ratio', fontsize=10)

ax_p.set_ylim(*LIM['pres']); ax_p.set_ylabel('Pressure (bar)')
ax_p.set_title('Pressure & choke', fontsize=10)

ax_c.set_ylim(0, 110); ax_c.set_ylabel('Choke opening (%)')

def line(ax, color, ls='-', lw=1.8, label=None, marker=None, ms=2.2, alpha=1.0, zorder=3):
     return ax.plot([], [], color=color, ls=ls, lw=lw, marker=marker, ms=ms,
                    alpha=alpha, zorder=zorder)[0]
     
L = {
     'q_raw'   : line(ax_q, ACCENT['raw'], ls='', marker='.', ms=2.4, alpha=0.7, zorder=2, label='Daily'),
     'q_sm'    : line(ax_q, ACCENT['oil'], label='30d median'),
     'wc_raw'  : line(ax_w, ACCENT['raw'], ls='', marker='.', ms=2.4, alpha=0.6, zorder=2),
     'wc_sm'   : line(ax_w, ACCENT['water'], label='Water cut'),
     'wor_sm'  : line(ax_wor, ACCENT['pressure'], lw=1.3, ls='--', label='WOR'),
     'g_raw'   : line(ax_g, ACCENT['raw'], ls='', marker='.', ms=2.4, alpha=0.7, zorder=2),
     'g_sm'    : line(ax_g, ACCENT['gas'], label='30d median'),
     'g_out'   : line(ax_g, ACCENT['flag'], ls='', marker='x', ms=6, label='Hampel outlier'),
     'bhp'     : line(ax_p, ACCENT['pressure'], label='BHP (valid)'),
     'whp'     : line(ax_p, ACCENT['water'], label='WHP'),
     'chk'     : line(ax_c, ACCENT['choke'], lw=1.2, alpha=0.9, label='Choke %'),
}
ax_q.legend(loc='lower left', bbox_to_anchor=(0.0, 0.08), fontsize=7.5)
ax_g.legend(loc='upper right', fontsize=7.5)

h1, l1 = ax_w.get_legend_handles_labels(); h2, l2 = ax_wor.get_legend_handles_labels()
ax_w.legend(h1 + h2, l1 + l2, loc='lower right', fontsize=7.5)

h1, l1 = ax_p.get_legend_handles_labels(); h2, l2 = ax_c.get_legend_handles_labels()
ax_p.legend(h1 + h2, l1 + l2, loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=7.5, frameon=False)


bands = []
for t , r in state.iterrows():
     col = STATE_COLOR[r['state']]
     if col:
          b = ax_q.axvspan(t - pd.Timedelta(days=30), t, ymin=0, ymax=0.06, color=col, alpha=0.9, lw=0)
          b.set_visible(False)
          bands.append((t, b))
leg_txt = [plt.Rectangle((0, 0), 1, 1, color=c) for s, c in STATE_COLOR.items() if c]
fig.legend(leg_txt, [s for s, c in STATE_COLOR.items() if c], loc='lower center', ncol=4,
           fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.0), title=None)


# event annotations (fix this one)
ann = []
Y0, placed = {'oil': 0.94, 'wc': 0.80, 'pres': 0.62}, {}
for t, panel, label in sorted(events, key=lambda e: e[0]):
     a = PANEL[panel]
     f = (t - t0) / (t1 - t0)
     ha = 'left' if f < 0.08 else 'right' if f > 0.92 else 'center'
     y = Y0[panel] - 0.06 * label.count('\n')
     for pf, py in placed.get(panel, []):
          if abs(pf - f) < 0.3 and abs(py - y) < 0.1:
               y -= 0.14
     placed.setdefault(panel, []).append((f, y))
     line_kw   = dict(xycoords=('data', 'axes fraction'), textcoords=('data', 'axes fraction'))
     conn      = a.annotate('', xy=(t, 0), xytext=(t, y), arrowprops=dict(arrowstyle='-', color=ACCENT['choke'], lw=0.8), **line_kw)
     box       = a.annotate(label, xy=(t, y), xytext=(t, y), fontsize=7.5, color=TEXT_COLOR, ha=ha, va='center',
                      bbox=dict(boxstyle='round,pad=0.25', fc=BG_COLOR, ec=ACCENT['choke'], lw=0.8), **line_kw)
     for o in (conn, box):
          o.set_visible(False)
     ann.append((t, [conn, box]))
     
cursors = [a.axvline(t0, color=TEXT_COLOR, lw=0.8, alpha=0.6, ls=':') for a in (ax_q, ax_w, ax_g, ax_p)]
title = fig.text(0.5, 0.965, f'Well {WELL} - Data QC & Surveillance Diagnostics',
                 ha='center', fontsize=13, fontweight='bold')
readout = fig.text(0.5, 0.925, '', ha='center', fontsize=9.5, color=ACCENT['choke']) # animated title, yang gerak gerak tu


def draw_upto(cur):
     """Reveal everything with date <= cur."""
     m = p.index <= cur
     ms = sm.index <= cur
     d, s = p[m], sm[ms]
     L['q_raw'].set_data(d.index, d['q_o'])
     L['q_sm'].set_data(s.index, s['q_o'])
     L['wc_raw'].set_data(d.index, d['WC'])
     L['wc_sm'].set_data(s.index, s['WC'])
     L['wor_sm'].set_data(s.index, s['WOR'])
     L['g_raw'].set_data(d.index, d['GOR'])
     L['g_sm'].set_data(s.index, s['GOR'])
     L['g_out'].set_data(d.index[d['out_GOR']], d['GOR'][d['out_GOR']])
     L['bhp'].set_data(d.index, d['BHP'])
     L['whp'].set_data(d.index, d['WHP'])
     L['chk'].set_data(d.index, d['CHK'])
     for t, b in bands:
          b.set_visible(t <= cur)
     for t, objs in ann:
          for o in objs:
               o.set_visible(t <= cur)
     for c in cursors:
          c.set_xdata([cur, cur])
     last = d.iloc[-1] if len(d) else None
     if last is not None:
          wc_now = s['WC'].iloc[-1] * 100 if len(s) else np.nan
          readout.set_text(f"{cur:%b %Y}   |   Np = {d['Np'].iloc[-1]/1E+06:.2F} MSm3   |   "
                           f"Water cut = {wc_now:.0f} %    |    Qo = {s['q_o'].iloc[-1]:,.0f} Sm3/d")
          
          
          
#    ======= STEP 6 =======
#     PNG *& GIF
#    ======================          

draw_upto(t1)
png_path = OUTPUT_DIR / f'PDA_01_QC_Dashboard{TAG}.png'
fig.savefig(png_path, dpi=130)
print(f"\n[Step 6] Saved {png_path.name}")

dates = pd.date_range(t0, t1, periods=GIF_FRAMES)
frames = list(dates) + [t1] * int(GIF_FPS * 2)
anim = FuncAnimation(fig, lambda c: draw_upto(c), frames=frames, interval=1000 / GIF_FPS)
gif_path = OUTPUT_DIR / f'PDA_01_Diagnostics{TAG}.gif'
anim.save(gif_path, writer=PillowWriter(fps=GIF_FPS))
print(f"[Step 6] Saved {gif_path.name} ({gif_path.stat().st_size/1E+06:.1f} MB)")
print("[Done]")