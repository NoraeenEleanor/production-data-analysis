"""
Part 2: Multi Model DCA with Segmentation & Forecast Uncertainty

Objective: Fit Arps (Exp / Hyp / Harm), SEPD & Duong on 2 (TWO) segments
split at the shut in that Part 1 flagged as an intervention signature,
select a model with ATCc, forecast to an economic limit with P90/P50/P10
(block bootstrap), and estimate the incremental reserves of the intervention:
    EUR (no intervention)   = Np at end of Segment 1    + Segment 1 model forecast
    EUR (with intervention) = Np at end of data         + Segment 2 model forecast
    
Note:   Models are fitted in log rate space (relative error), because the rate
        spans two orders of magnitude. A linear least square fit is dominated by
        the early high rates and can miss the low raet tail that controls
        remaining reserves. R2 is still reported on the linear scale so it stays
        comparable with the earlier post's Part 1.
                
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
from matplotlib.gridspec import GridSpec
from scipy.optimize import curve_fit, brentq
from scipy.integrate import quad

warnings.filterwarnings('ignore')


# ======= CONFIG =======

try:
    HERE = Path(__file__).resolve().parent
except NameError:
    HERE = Path.cwd()
    

ap = argparse.ArgumentParser()
ap.add_argument('--input',  default=str(HERE / 'Volve_production_data.xlsx'))
ap.add_argument('--outdir', default=str(HERE))
args, unknown = ap.parse_known_args() 
INPUT_FILE, OUTPUT_DIR = Path(args.input), Path(args.outdir)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

WELL        = '15/9-F-12'
MIN_HRS     = 2
GAP_DAYS    = 30
D_WC_STEP   = 0.15
MIN_DAYS_M  = 5
Q_ECON      = 50.0
Q_SENS      = [10.0, 25.0, 50.0]
HORIZON_D   = 20 * 365
N_BOOT      = 300
BLOCK       = {1: 6, 2: 4}
SEED        = 42
SM3_TO_BBL  = 6.2898
AICC_TIE    = 2.0
GIF_FPS     = 6

# ------- color setting -------
BG_COLOR, PANEL_COLOR, TEXT_COLOR, GRID_COLOR = '#0D1117', '#161B22', '#E6EDF3', '#4A5568'
ACCENT = {
    'seg1'      : '#3DCD6F',
    'seg2'      : '#4FA3FF',
    'raw'       : '#6B7686',
    'cf'        : '#FFA500',
    'fc'        : '#FF2FB0',
    'econ'      : '#FFE600',
}
M_COLOR = {
    'Exponential'   : '#B99320',
    'Hyperbolic'    : '#9B7BFF',
    'Harmonic'      : '#39FF88',
    'SEPD'          : '#D2238F',
    'Duong'         : '#FFA500',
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
#    Load & Filter & normalize
#    ======================

df = pd.read_excel(INPUT_FILE, sheet_name='Daily Production Data')
raw = (df[df['NPD_WELL_BORE_NAME'] == WELL]
       .sort_values('DATEPRD').set_index('DATEPRD').copy())

vols        = raw[['BORE_OIL_VOL', 'BORE_WAT_VOL', 'BORE_GAS_VOL']]
valid       = (raw['ON_STREAM_HRS'] >= MIN_HRS) & (raw['BORE_OIL_VOL'] > 0) & ~(vols < 0).any(axis=1)
p           = raw[valid].copy()
hrs         = p['ON_STREAM_HRS'].clip(upper=24)
p['q_o']    = p['BORE_OIL_VOL'] / hrs * 24
p['WC']     = p['BORE_WAT_VOL'] / (p['BORE_OIL_VOL'] + p['BORE_WAT_VOL'])
Np_all      = raw['BORE_OIL_VOL'].fillna(0).clip(lower=0).cumsum()

print(f"[Step 1] {WELL}: {len(raw)} rows -> {len(p)} valid producing days | "
      f"Np (actual, whole record) = {Np_all.iloc[-1]/1E+06:.3f} MSm3")



#    ======= STEP 2 =======
#    Peak, intervention gap, segment definition
#    ======================

sm_q = p['q_o'].rolling('30D', center=True, min_periods=5).median()
t_peak = sm_q.idxmax()

idx     = p.index.to_series()
gaps    = pd.DataFrame({'start': idx.shift(1), 'end': idx, 'days': idx.diff().dt.days}).dropna()
gap     = None
for _, g in gaps[gaps['days'] > GAP_DAYS].iterrows():
    before  = p.loc[g['start'] - pd.Timedelta(days=60):g['start'], 'WC'].median()
    after   = p.loc[g['end']:g['end'] + pd.Timedelta(days=60), 'WC'].median()
    if abs(after - before) > D_WC_STEP:
        gap     = g
        d_wc    = (after - before) * 100
if gap is None:
    raise ValueError('No intervention signature found - single segment DCA only (see Part 1).')
t_gs, t_ge = gap['start'], gap['end']       # last producing day / restart day

seg         = {1: p.loc[t_peak:t_gs].copy(), 2: p.loc[t_ge:].copy()}
t0          = {1: t_peak, 2: t_ge}
Np_s1_end   = Np_all.loc[:t_gs].iloc[-1]
Np_end      = Np_all.iloc[-1]

print(f"[Step 2] Peak {t_peak.date()} ({sm_q.max():,.0f} Sm3/d) | shut in {t_gs.date()} -> {t_ge.date()} "
      f"({int(gap['days'])} d, dWC = {d_wc:+.0f} pts)")

print(f"        Segment 1: {t_peak.date()} -> {t_gs.date()} | Segment 2: {t_ge.date()} -> {p.index.max().date()}")

print(f"        Np at end of Segment 1 = {Np_s1_end/1E+06:.3f} MSm3 | Np at end of data = {Np_end/1E+06:.3f} MSm3")


def monthly(s, t_zero):
    """MOnthly mean rate at the mean time of its valid days (partial months wighted correctly)."""
    d = s.assign(td=(s.index - t_zero).days, m=s.index.to_period('M'))
    g = d.groupby('m').agg(t=('td', 'mean'), q=('q_o', 'mean'), n=('td', 'size'))
    return g[g['n'] >= MIN_DAYS_M].reset_index(drop=True)

mon = {k: monthly(seg[k], t0[k]) for k in seg}
for k in mon:
    print(f"        Segment {k}: {len(mon[k])} monthly points, q from {mon[k]['q'].iloc[0]:,.0f} to {mon[k]['q'].iloc[-1]:,.0f} Sm3/d")
    
    
    
#    ======= STEP 3 =======
#    Decline Models
#    ======================

def m_exp(t, qi, Di)        : return qi * np.exp(-Di * t)
def m_hyp(t, qi, Di, b)     : return qi / (1 + b * Di * t) ** (1 / b)
def m_harm(t, qi, Di)       : return qi / (1 + Di * t)
def m_sepd(t, qi, tau, n)   : return qi * np.exp(-(t / tau) ** n)
def m_duong(t, qi, a, m)    :
    ts = np.where(t <= 0, 0.5, t)
    return qi * ts ** (-m) * np.exp(np.clip((a / (1 - m)) * (ts ** (1 - m) - 1), -50, 50))

# name: (function, p0 builder, bounds, number of parameters)
MODELS = {
    'Exponential'   : (m_exp,   lambda q0: [q0, 1E-03],         ([0, 0], [np.inf, 1]), 2),
    'Hyperbolic'    : (m_hyp,   lambda q0: [q0, 1E-03, 0.3],    ([0, 0, 1E-03], [np.inf, 1, 2]), 3),
    'Harmonic'      : (m_harm,  lambda q0: [q0, 1E-03],         ([0, 0], [np.inf, 1]), 2),
    'SEPD'          : (m_sepd,  lambda q0: [q0, 500, 0.8],      ([0, 1, 0.01], [np.inf, 10000, 2]), 3),
    'Duong'         : (m_duong, lambda q0: [q0, 0.1, 0.9],      ([0, 1E-04, 0.5], [1E+06, 2, 1.2]), 3),
}


def aicc(rss, n, k):
    return n * np.log(rss / n) + 2 * k + 2 * k * (k + 1) / max(n - k - 1, 1)


def fit_log(f, t, q, p0, bnds, maxfev=20000):
    """Least squares on ln(q): residuals are relative errors, so the low rate tail counts."""
    lf = lambda tt, *pp: np.log(np.maximum(f(tt, *pp), 1E-09))
    return curve_fit(lf, t, np.log(q), p0=p0, bounds=bnds, maxfev=maxfev)[0]


def fit_all(t, q):
    rows, popts = [], {}
    for name, (f, p0, bnds, k) in MODELS.items():
        try:
            po = fit_log(f, t, q, p0(q[0]), bnds)
        except Exception:
            continue
        rss = float(((np.log(q) - np.log(np.maximum(f(t, *po), 1E-09))) ** 2).sum())
        r2 = 1 - float(((q - f(t, *po)) ** 2).sum()) / float(((q - q.mean()) ** 2).sum())
        rows.append(dict(model=name, k=k, params=np.round(po, 5), R2=r2,
                         RMSE=np.sqrt(((q - f(t, *po)) ** 2).mean()), AICc=aicc(rss, len(t), k)))
        popts[name] = po
    tab = pd.DataFrame(rows).set_index('model')
    tab['dAICc'] = tab['AICc'] - tab['AICc'].min()
    return tab, popts


def pick_model(tab):
    """Lowest AICc; if several are within AICC_TIE, take the one with fewest parameters."""
    cand = tab[tab['dAICc'] <= AICC_TIE]
    return cand.sort_values(['k', 'AICc']).index[0]

fits, pref, popt = {}, {}, {}
for k in (1 ,2):
    fits[k], popt[k] = fit_all(mon[k]['t'].values, mon[k]['q'].values)
    pref[k] = pick_model(fits[k])
    
    print(f"\n[Step 3] Segment {k} fit (n = {len(mon[k])} months):")
    print(fits[k][['k', 'params', 'R2', 'RMSE', 'AICc', 'dAICc']].round(4).to_string())
    print(f"        -> preferred: {pref[k]} (R2 alone would pick {fits[k]['R2'].idxmax()})")
    
    
    
#    ======= STEP 4 =======
#    Remaining reserves, EUR, economic limit sensitivity
#    ======================

def remaining (f, po, t_last, q_econ):
    """Volume (Sm3) from t_last to the time the model hits q_econ. Returns (volume, T_econ, capped)."""
    if f(t_last, *po) <= q_econ:
        return 0.0, t_last, False
    g = lambda t: f(t, *po) - q_econ
    capped = g(t_last + HORIZON_D) > 0
    T = t_last + HORIZON_D if capped else brentq(g, t_last, t_last + HORIZON_D)
    vol, _ = quad(f, t_last, T, args=tuple(po), limit=200)
    return vol, T, capped

t_last = {k: float(mon[k]['t'].iloc[-1]) for k in (1, 2)}
t_end  = {k: float((seg[k].index.max() - t0[k]).days) for k in (1, 2)}

rows = []
for name in MODELS:
    if name in popt[1] and name in popt[2]:
        r1, T1, c1 = remaining(MODELS[name][0], popt[1][name], t_end[1], Q_ECON)
        r2, T2, c2 = remaining(MODELS[name][0], popt[2][name], t_end[2], Q_ECON)
        rows.append(dict(model=name, EUR_noint_MSm3=(Np_s1_end +r1) / 1E+06,
                         EUR_with_MSm3=(Np_end + r2) / 1E+06,
                         incr_kSm3=((Np_end + r2) - (Np_s1_end + r1)) / 1E+03,
                         capped=c1 or c2))
eur_models = pd.DataFrame(rows).set_index('model')

print(f"\n[Step 4] EUR by model (Q_econ = {Q_ECON:.0f} Sm3/d); preferred models: S1={pref[1]}, S2={pref[2]}")
print(eur_models.round(3).to_string())

sens = []
for q in Q_SENS:
    r1, _, _ = remaining(MODELS[pref[1]][0], popt[1][pref[1]], t_end[1], q)
    r2, _, _ = remaining(MODELS[pref[2]][0], popt[2][pref[2]], t_end[2], q)
    sens.append(dict(Q_econ_Sm3d=q, EUR_noint_MSm3=(Np_s1_end + r1) / 1E+06,
                     EUR_with_Sm3=(Np_end + r2) / 1E+06,
                     incr_kSm3=((Np_end + r2) - (Np_s1_end + r1)) / 1E+03))
sens = pd.DataFrame(sens).set_index('Q_econ_Sm3d')

print("\n[Step 4] Economic limit sensitivity (preferred models):")
print(sens.round(3).to_string())




#    ======= STEP 5 =======
#    Forecast uncertainty - residual block bootsrap on the preferred models
#    ======================

rng = np.random.default_rng(SEED)

def bootstrap(k):
    name        = pref[k]
    f, bnds     = MODELS[name][0], MODELS[name][2]
    t, q        = mon[k]['t'].values, mon[k]['q'].values
    po0         = popt[k][name]
    lfit        = np.log(np.maximum(f(t, *po0), 1E-09))
    res, n, L   = np.log(q) - lfit, len(t), BLOCK[k]
    draws       = []
    for _ in range(N_BOOT):
        starts = rng.integers(0, n - L + 1, int(np.ceil(n / L)))
        r_star = np.concatenate([res[s:s + L] for s in starts])[:n]
        try:
            po = fit_log(f, t, np.exp(lfit + r_star), po0, bnds, maxfev=5000)
        except Exception:
            continue
        v, T, _ = remaining(f, po, t_end[k], Q_ECON)
        draws.append((po, v))
    return draws

boot = {k: bootstrap(k) for k in (1, 2)}
rem1 = np.array([v for _, v in boot[1]]); rem2 = np.array([v for _, v in boot[2]])
m = min(len(rem1), len(rem2))
eur_cf, eur_act = Np_s1_end + rem1[:m], Np_end + rem2[:m]
incr = eur_act - eur_cf


def pct(a): # P90 = low (90% chance of exceeding), P10 = high
    return np.percentile(a, 10), np.percentile(a, 50), np.percentile(a, 90)


P = {'cf': pct(eur_cf), 'act': pct(eur_act), 'incr': pct(incr)}

print(f"\n[Step 5] Bootstrap ({m} valid draws per segment, block resampling of monthly residuals)")
for key, lab in (('cf', 'EUR no intervention '), ('act', 'EUR with intervention'), ('incr', 'Incremental        ')):
    lo, md, hi = P[key]
    print(f"    {lab}: P90 {lo/1E+06:6.3f} | P50 {md/1E+06:6.3f} | P10 {hi/1E+06:6.3f} MSm3     "
          f"(P50 = {md*SM3_TO_BBL/1E+06:6.2f} MMbbl)")

print(f"    Incremental P50 = {P['incr'][1]/1E+03:,.0f} kSm3 = {P['incr'][1]*SM3_TO_BBL/1E+03:,.0f} Mbbl")
rp = {'cf': pct(rem1), 'act': pct(rem2)}

print(f"    Remaining reserves from last data point (kSm3): "
      f"no-intervention P90/P50/P10 = {rp['cf'][0]/1E+03:.0f}/{rp['cf'][1]/1E+03:.0f}/{rp['cf'][2]/1E+03:.0f} | "
      f"Segment 2 P90/P50/P10 = {rp['act'][0]/1E+03:.0f}/{rp['act'][1]/1E+03:.0f}/{rp['act'][2]/1E+03:.0f}")

print("     NOTE: bands capture parameter uncertainty only (no model choice or the no intervention assumption);")

print("     ~95% OF EUR is already produced, so total EUR bands are narrow by construction.")

# forecast dans on a calendar grid
def fan(k, n_pts=120):
    """Forecast P90-P10 band, drawn from the last data point to the P50 ecomonic limit time."""
    f, po = MODELS[pref[k]][0], popt[k][pref[k]]       
    _, T50, _ = remaining(f, po, t_end[k], Q_ECON)
    tg = np.linspace(t_end[k], T50, n_pts)
    R = np.array([f(tg, *po_i) for po_i, _ in boot[k]])
    return dict(dates=t0[k] + pd.to_timedelta(tg, unit='D'), p50=f(tg, *po),
                lo=np.percentile(R, 10, axis=0), hi=np.percentile(R, 90, axis=0))
    
FAN = {1: fan(1), 2: fan(2)}



#    ======= STEP 6 =======
#    Export results
#    ======================    

out = []
for k in (1, 2):
    for name, r in fits[k].iterrows():
        out.append(dict(table='fit', segment=k, model=name, params=str(r['params']), R2=r['R2'],
                        RMSE=r['RMSE'], AICc=r['AICc'], dAICc=r['dAICc'], preferred=(name == pref[k])))
pd.DataFrame(out).to_csv(OUTPUT_DIR / 'PDA_02_DCA_fits.csv', index=False)
with open(OUTPUT_DIR / 'PDA_02_DCA_EUR.csv', 'w') as fh:
    eur_models.round(4).to_csv(fh, index_label='EUR_by_model')
    fh.write('\n')
    sens.round(4).to_csv(fh, index_label='sensitivity')
    fh.write('\n')
    pd.DataFrame({k: [v / 1E+06 for v in P[k]] for k in P}, index=['P90_MSm3', 'P50_MSm3', 'P10_MSm3']).round(4).to_csv(fh, index_label='bootstrap')

print(f"\n[Step 6] Saved PDA_02_DCA_fits.csv and PDA_02_DCA_EUR.csv")


