"""
Part 2: Rate Transient Analysis I (RTA I): Fetkovich Type Curve Match
        Blasingame Diagnostics
        
Well:   15/9-F-14 (primary, BHP gauge valid 2008-2016),
        15/9-F-12 (cross-check, gauge valid to Oct 2010)

Objective: Test whether the decline of F-14 looks like depletion (BDF) or like
           something else, using pressure-normalized rate (q / dP, dP = Pi-Pwf)
           on two basis:
                OIL     : oil rate only (what the earlier post did)
                LIQUID  : oil + water rate (pseudo single phase, removes the WC effect)
           1. Fetkovich: analytical constant Pwf closed circular reservoir solution
              (Stehfest inversion), type-curve stems for several r_eD, matched to the
              data by least squares in log-log space
           2. Blasingame: rate integral and rate integral derivative vs. MBAL time,
              plus the late time log-log slope (-1 = boundary dominated / harmonic)
    
Note:   The Blasingame part is diagnostic (no type curve match). kh (oil basis) uses Bo
        an mu from the PVT report; k, re and OOIP are only computed if ct can be built
        (cw, cf supplied) AND the matched stem is not at the edge of the stem set
        (otherwise the boundary is not constrained).
                
Pres = Reservoir Temperature
"""

import argparse
import warnings
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use ('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.integrate import cumulative_trapezoid
from scipy.special import ive, kve

warnings.filterwarnings('ignore')


# ======= CONFIG =======

try:
    HERE = Path(__file__).resolve().parent
except NameError:
    HERE = Path.cwd()
    

ap = argparse.ArgumentParser()
ap.add_argument('--input',  default=str(HERE / 'Volve_production_data.xlsx'))
ap.add_argument('--cpi',    default=str(HERE / '15_9-19_BT2_CPI.csv'))
ap.add_argument('--las',    default=str(HERE / '159-19BT2_LFP.las'))
ap.add_argument('--outdir', default=str(HERE))
ap.add_argument('--well',   default='15/9-F-14')
ap.add_argument('--xwell',  default='15/9-F-12')
args, _ = ap.parse_known_args()
INPUT_FILE, OUTPUT_DIR = Path(args.input), Path(args.outdir)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
WELL, XWELL = args.well, args.xwell

PI_BAR      = 332.8         # Pi (2008 PVT report, as in the earlier post)
MIN_HRS     = 2
BHP_MIN     = 50.0          # (bar) below this a BHP reading is a gauge dropout
HAMPEL_K    = 4.0
N_BINS      = 36            # log-spaced time bins used for the type-curve match
RED_STEMS   = [5, 10, 20, 50, 100, 200, 500, 1000, 3000, 10000, 30000]    # r_eD = re/rw
BDF_TDD     = 0.3           # Fetkovich: BDF starts around t_Dd = 0.3
BDF_SLOPE   = (-1.3, -0.7)  # late time lol-log slope window that is accepted as BDF
LATE_FRAC   = 0.30          # last 30% of the points are used for the late time slope
GIF_FPS     = 6


# PVT block. Values from ResLab report 70-00286 (May 2008), well 15/9-F-4, MDT bottle 6103-MA, 107 C:
#   Pres 332.8 bar (Table 2.1.1) | Pb 213.1 bar (Table 4.4.1) | co at Pres 1.549e-4 1/bar (Table 4.4.1)
#   Bo at Pres 1.353 (single stage, Table 4.3.1; the 2-stage-derived value is 1.334) | mu at Pres 0.709 cP (Table 4.5.1)
#   cw (water) and cf (rock) compressibility are NOT in this report: leave None unless you have them from another
# source; total compressibility ct = co*(1-Sw) + cw*Sw + cf is then computed with the analog Sw from the log
PVT = dict(Bo         = 1.353,      # rm3/Sm3 at Pres)
           mu_cP      = 0.709,      # oil viscosity at Pres
           pb_bar     = 213.1,
           co_per_bar = 1.549E-04,  # oil compressibility at Pres
           cw_per_bar = None,       # water compressibility (not in the PVT report)
           cf_per_bar = None,       # rock compressibility (not in PVT report)
           rw_m       = 0.108       # wellbore radius (8.5in hole)
)

# ------- color setting -------
BG_COLOR, PANEL_COLOR, TEXT_COLOR, GRID_COLOR = '#0D1117', '#161B22', '#E6EDF3', '#4A5568'
ACCENT = {
    'oil'       : '#3DCD6F',
    'liq'       : '#4FA3FF',
    'stem'      : '#FF2FB0',
    'stem2'     : '#FFA500',
    'wc'        : '#FFE600',
    'x'         : '#9CA5AF',
    'ref'       : '#E6EDF3'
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
#    Net pay & porosity from logs (analog well, optional)
#    ======================

# NOTE: these logs are from well 15/9-19 BT2, not from F-14 OR F-12. They are an analog only and
#       are used only if the PVT block above is filled (for kh / OOIP).
h_net = phi = sw = np.nan
try:
    import lasio
    cpi = pd.read_csv(args.cpi)
    cpi = cpi[cpi['PHIF'] != -999.25]
    lfp = lasio.read(args.las).df().reset_index()
    m   = pd.merge_asof(lfp.sort_values('DEPTH'), cpi[['DEPTH', 'SW']].sort_values('DEPTH'),
                      on='DEPTH', direction='nearest', tolerance=0.2).dropna(subset=['LFP_VSH', 'LFP_PHIE', 'SW'])
    net = m[(m['LFP_VSH'] < 0.5) & (m['LFP_PHIE'] > 0.10) & (m['SW'] < 0.6)]
    h_net, phi, sw = len(net) * 0.1524, net['LFP_PHIE'].mean(), net['SW'].mean()
    print(f"[Step 1] Analog net pay (15/9-19 BT2): h = {h_net:.2f} m, phi = {phi:.3f}, Sw = {sw:.2f} ({len(net)} samples)")

except Exception as e:
    print(f"[Step 1] Log files not used ({type(e).__name__}); kh / OOIP need them only if PVT is filled")
    
    
    
#    ======= STEP 2 =======
#    Production data -> pressure-normalized rates for a well
#    ======================    

raw_all = pd.read_excel(INPUT_FILE, sheet_name='Daily Production Data')

def hampel(s, win=15, k=HAMPEL_K):
    med = s.rolling(win, center=True, min_periods=5).median()
    mad = (s - med).abs().rolling(win, center=True, min_periods=5).median()
    return (s - med).abs() > k * 1.4826 * mad.clip(lower=s.abs().median() * 0.01)
    
    
def prep(well):
    w               = (raw_all[raw_all['NPD_WELL_BORE_NAME'] == well].sort_values('DATEPRD').set_index('DATEPRD'))
    oil, wat        = w['BORE_OIL_VOL'].fillna(0).clip(lower=0), w['BORE_WAT_VOL'].fillna(0).clip(lower=0)
    t_start         = w.index[(oil > 0) & (w['ON_STREAM_HRS'] > 0)][0]
    cum_o, cum_l    = oil.cumsum(), (oil + wat).cumsum()
    d               = w[(w['ON_STREAM_HRS'] >= MIN_HRS) & (w['BORE_OIL_VOL'] > 0) & (w['BORE_WAT_VOL'] >= 0)
                        & (w['AVG_DOWNHOLE_PRESSURE'] >= BHP_MIN)].copy()
    d               = d[~hampel(d['AVG_DOWNHOLE_PRESSURE'])]    # drop gauge dropoutss / spikes
    h24             = d['ON_STREAM_HRS'].clip(upper=24)
    d['qo']             = d['BORE_OIL_VOL'] / h24 * 24
    d['ql']             = (d['BORE_OIL_VOL'] + d['BORE_WAT_VOL']) / h24 * 24
    d['WC']             = d['BORE_WAT_VOL'] / (d['BORE_OIL_VOL'] + d['BORE_WAT_VOL'])
    d['pwf']            = d['AVG_DOWNHOLE_PRESSURE']
    d['dp']             = PI_BAR - d['pwf']
    d['t']              = (d.index - t_start).days.astype(float) + 1.0      # days since first production
    d['Np'], d['Lp']    = cum_o.reindex(d.index), cum_l.reindex(d.index)
    d                   = d[d['dp'] > 5]
    return d

D = {WELL: prep(WELL), XWELL: prep(XWELL)}
for k, d in D.items():
    print(f"[Step 2] {k}: {len(d)} usable days, {d.index.min().date()} -> {d.index.max().date()}, "
          f"WC {d['WC'].iloc[:30].median()*100:.0f} -> {d['WC'].iloc[-30:].median()*100:.0f} %, "
          f"Pwf {d['pwf'].iloc[:30].median():.0f} -> {d['pwf'].iloc[-30:].median():.0f} bar")
    
    
    
#    ======= STEP 3 =======
#    Fetkovich stems - constant Pwf, closed circular reservoir (Laplace + Stehfest)
#    ======================

def stehfest_weights(N=12):
    V = np.zeros(N)
    for i in range(1, N + 1):
        s = 0.0
        for k in range((i + 1) // 2, min(i, N // 2) + 1):
            s += (k ** (N // 2) * factorial(2 * k) /
                  (factorial(N // 2 - k) * factorial(k) * factorial(k - 1) * factorial(i - k) * factorial(2 * k - i)))
        V[i - 1] = (-1) ** (i + N // 2) * s
    return V

SV = stehfest_weights(12)


def pwd_laplace(s, red):
    """Constant rate wellbore pressure in Laplace space (scaled Bessel functions avoid overflow)."""
    a   = np.sqrt(s); b = a * red; e = np.exp(2 * (a - b))
    num = kve(0, a) * ive(1, b) + ive(0, a) * kve(1, b) * e
    den = ive(1, b) * kve(1, a) - kve(1, b) * ive(1, a) * e
    return num / (s * a * den)


def q_d(td, red):
    """Dimensionless constant Pwf rate: q~ = 1 / (s^2 * pwD~)."""
    ln2 = np.log(2.0)
    return np.array([ln2 / t * sum(v * (1.0 / ((i * ln2 / t) ** 2 * pwd_laplace(i * ln2 / t, red)))
                                   for i , v in enumerate(SV, start=1)) for t in np.atleast_1d(td)])
    
    
def pwd(td, red):
    ln2 = np.log(2.0)
    return ln2 / td * sum(v * pwd_laplace(i * ln2 / td, red) for i, v in enumerate(SV, start=1))

TDD     = np.geomspace(1E-04, 8.0, 150)
STEMS   = {}
for red in RED_STEMS:
    f   = np.log(red) - 0.5
    td  = TDD * (red ** 2 - 1) * f / 2
    ok  = td >= 0.1
    STEMS[red] = (TDD[ok], q_d(td[ok], red) * f)
    
print(f"\n[Step 3] Fetkovich stems built for r_eD = {RED_STEMS}")
print(f"           check vs. pseudo steady-state formula (r_eD = 100, t_D = 1E04): "
      f"p_wD = {pwd(1E04, 100):.3f} vs. {2E04/(100**2-1) + np.log(100) - 0.75:.3f}")



#    ======= STEP 4 =======
#    Match each basis to the stems (least squares in log-log space)
#    ======================

def log_bins(t, y, n=N_BINS):
    edges   = np.geomspace(t.min(), t.max() + 1E-09, n + 1)
    idx     = np.digitize(t, edges[1:-1])
    tb, yb  = [], []
    for i in range(n):
        sel = idx == i
        if sel.sum() >= 2:
            tb.append(np.median(t[sel])); yb.append(np.median(y[sel]))
    return np.array(tb), np.array(yb)


def fetkovich_match(tb, yb):
    best = None
    tm_grid = np.geomspace(tb.max() / 8.0, tb.min() / 1E-04, 400)
    for red, (tdd, qdd) in STEMS.items():
        lt, lq = np.log(tdd), np.log(qdd)
        for tm in tm_grid:
            x = np.log(tb / tm)
            if x.min() < lt.min() or x.max() > lt.max():
                continue
            res = np.log(yb) - np.interp(x, lt, lq)
            rm = res.mean()
            rmse = np.sqrt(((res - rm) ** 2).mean())
            if best is None or rmse < best['rmse']:
                best = dict(red=red, tm=tm, rm=np.exp(rm), rmse=rmse)
    return best


def basis_series(d, basis):
    q = d['qo'] if basis == 'oil' else d['ql']
    return q, q / d['dp']

results, FET = [], {}
for well, d in D.items():
    for basis in ('oil', 'liquid'):
        q, y                = basis_series(d, basis)
        tb, yb              = log_bins(d['t'].values, y.values)
        mt                  = fetkovich_match(tb, yb)
        FET[(well, basis)]  = (tb, yb, mt)
        t_bdf               = BDF_TDD * mt['tm']
        reached             = t_bdf <= d['t'].max()
        results.append(dict(well=well, basis=basis, r_eD=mt['red'], rmse_ln=mt['rmse'],
                            q_dp_match=mt['rm'], t_match_d=mt['tm'], t_BDF_d=t_bdf,
                            BDF_reached=reached))
    res = pd.DataFrame(results)
    
    print("\n[Step 4] Fetkovich match (stem chosen by least squares):")
    print(res.round(3).to_string(index=False))
    
    
    
#    ======= STEP 5 =======
#    Blasingame diagnostics - rate integral, deriv, late-time slope
#    ======================

def bourdet(x, y, L=0.2):
    """Bourdet deriv dy/dln(x) with smoothing window L (in ln x) - tames the noise of np.gradient."""
    lx, n   = np.log(x), len(x)
    out     = np.full(n, np.nan)
    for i in range(1, n - 1):
        j       = np.where(lx <= lx[i] - L)[0]; k = np.where(lx >= lx[i] + L)[0]
        j       = j[-1] if len(j) else i - 1
        k       = k[0] if len(k) else i + 1
        d1, d2  = (y[i] - y[j]) / (lx[i] - lx[j]), (y[k] - y[i]) / (lx[k] - lx[i])
        w1, w2  = lx[k] - lx[i], lx[i] - lx[j]
        out[i]  = (d1 * w1 + d2 * w2) / (w1 + w2)
    out[0], out[-1] = out[1], out[-2]
    return out


def blasingame(d, basis):
    q, _    = basis_series(d, basis)
    cum     = d['Np'] if basis == 'oil' else d['Lp']
    wk      = pd.DataFrame({'q': q.resample('W').mean(), 'dp':d['dp'].resample('W').mean(),
                       'cum': cum.resample('W').last()}).dropna()
    wk['date']  = wk.index
    wk['qdp']   = wk['q'] / wk['dp']
    wk['tmb']   = wk['cum'] / wk['q']       # MBAL time (days)
    wk          = wk.sort_values('tmb').reset_index(drop=True)
    wk['qi']    = cumulative_trapezoid(wk['qdp'], wk['tmb'], initial=0) / wk['tmb']
    wk          = wk.iloc[1:].reset_index(drop=True)
    wk['qid']   = np.abs(bourdet(wk['tmb'].values, wk['qi'].values))
    n           = max(int(len(wk) * LATE_FRAC), 8)
    late        = wk.iloc[-n:]
    slope       = np.polyfit(np.log(late['tmb']), np.log(late['qdp']), 1)[0]
    return wk, slope

BL, slopes = {}, {}
for well, d in D.items():
    for basis in ('oil', 'liquid'):
        BL[(well, basis)], slopes[(well, basis)] = blasingame(d, basis)
print(f"\n[Step 5] Late time log-log slope of q/dP vs. material balance time (last {LATE_FRAC*100:.0f} % of points)")
print(f"           accepted BDF window: {BDF_SLOPE[0]} to {BDF_SLOPE[1]} (-1 = harmonic, boundary dominated)")

for (well, basis), s in slopes.items():
    flag = 'BDF-like' if BDF_SLOPE[0] <= s <= BDF_SLOPE[1] else 'not BDF'
    print(f"          {well:10s} {basis:7s} slope = {s:6.2f}  -> {flag}")
res['late_slope']   = [slopes[(w, b)] for w, b in zip(res['well'], res['basis'])]
res['BDF_like']     = [BDF_SLOPE[0] <= s <= BDF_SLOPE[1] for s in res['late_slope']]



#    ======= STEP 6 =======
#    PVT checks & PVT dependent outputs
#    ======================

C_Q = (1 / 86400) * 1E-03 / (2 * np.pi * 9.869233E-16 * 1E05)
C_T = 9.869233E-16 * 86400 / (1E-03 * 1E-05)
print("\n[Step 6] PVT checks and PVT dependent results")

for well, d in D.items():
    print(f"        {well}: Pwf below Pb ({PVT['pb_bar']} bar) on {(d['pwf'] < PVT['pb_bar']).mean()*100:.1f} % of usable days "
          f"(min Pwf {d['pwf'].min():.0f} bar)")
    
ct = None
if all(PVT[k] is not None for k in ('co_per_bar', 'cw_per_bar', 'cf_per_bar')) and np.isfinite(sw):
    ct = PVT['co_per_bar'] * (1 - sw) + PVT['cw_per_bar'] * sw + PVT['cf_per_bar']
res['kh_oil_mDm'] = np.nan
for i, row in res.iterrows():
    if row['basis'] != 'oil':
        continue
    mt  = FET[(row['well'], 'oil')][2]
    f   = np.log(mt['red']) - 0.5
    kh  = mt['rm'] * C_Q * PVT['Bo'] * PVT['mu_cP'] * f
    res.loc[i, 'kh_oil_mDm'] = kh
    print(f"            {row['well']:10s} oil basis: effective kh to oil = {kh:8.0f} mD.m (apparent; r_eD = {mt['red']})")
    
    edge = mt['red'] == max(RED_STEMS)
    if ct is not None and not edge:
        k       = phi * PVT['mu_cP'] * ct * PVT['rw_m'] ** 2 * (mt['red'] ** 2 - 1) * f / (2 * C_T * mt['tm'])
        re      = mt['red'] * PVT['rw_m']
        ooip    = np.pi * re ** 2 * h_net * phi * (1 - sw) / PVT['Bo']
        print(f"                        k(t-match) = {k:.0f} mD | re = {re:.0f} m | OOIP (analog h) = {ooip/1E06:.2f} MSm3")
    else:
        why = 'cw / cf not supplied (ct cannot be built)' if ct is None else 'matched stem is at the edge (boundary not constrained)'
        print(f"                        k, re and OOIP not computed: {why}")
        
res.round(4).to_csv(OUTPUT_DIR / 'PDA_03_RTA_results.csv', index=False)

