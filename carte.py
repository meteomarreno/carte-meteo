#!/usr/bin/env python3
"""MeteoMarreno - carte di neve, precipitazioni e vento da piu' modelli, sull'altezza vera dei rilievi.
Uso: python carte.py [--inizio 2027-01-02T03:00] [--ore 72] [--uscita uscita]   (orari UTC, ore multiple di 3)"""
import argparse, json, math, os, tempfile, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import numpy as np
from scipy.spatial import Delaunay

QUI = os.path.dirname(os.path.abspath(__file__))
LON0, LON1, LAT0, LAT1, NX, NY = 9.05, 13.12, 43.55, 45.20, 978, 550   # tutta la regione, circa 330 m
GLON, GLAT = np.meshgrid(np.linspace(LON0, LON1, NX), np.linspace(LAT0, LAT1, NY))
DWD = "https://opendata.dwd.de/weather/nwp/v1/m"
HUB = "https://meteohub.agenziaitaliameteo.it/nwp/ICON-2I_SURFACE_PRESSURE_LEVELS"
ECM = "https://data.ecmwf.int/forecasts"
DEM = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium"
# peso iniziale (scelta ragionata, da sostituire con la verifica sulle stazioni), ore massime, corse
MODELLI = {"ICON-2I": dict(peso=1.0, max=72, corse=(0, 12)),
           "ICON-D2": dict(peso=1.0, max=48, corse=range(0, 24, 3)),
           "ICON-EU": dict(peso=0.7, max=120, corse=(0, 6, 12, 18)),
           "ECMWF":   dict(peso=0.7, max=144, corse=(0, 12))}
G_T, G_TD, G_TW = 0.0062, 0.0045, 0.0055   # gradienti verticali, gradi/m
TW_NEVE, TW_PIOGGIA = 0.2, 1.4             # bulbo umido: tutta neve / tutta pioggia


# ---------- rete ----------
def scarica(url, intervallo=None, tentativi=3):
    h = {"User-Agent": "MeteoMarreno-carte/0.1 (+https://www.meteomarreno.it)"}
    if intervallo: h["Range"] = "bytes=%d-%d" % intervallo
    for i in range(tentativi):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120) as r:
                if intervallo and r.status != 206: raise IOError("intervallo ignorato: " + url)
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): raise FileNotFoundError(url)
            err = e
        except OSError as e: err = e
        time.sleep(3 * (i + 1))
    raise err

def esiste(url):
    try: scarica(url, (0, 3), 2); return True
    except Exception: return False


# ---------- GRIB ----------
def messaggi(dati, coord=False):
    """[(inizio_h, fine_h, valori, lat, lon)] per ogni messaggio del file."""
    import eccodes as ec
    out = []
    with tempfile.TemporaryFile() as f:
        f.write(dati); f.seek(0)
        while (g := ec.codes_grib_new_from_file(f)) is not None:
            try:
                ec.codes_set(g, "stepUnits", "m")
                a, b = ec.codes_get_long(g, "startStep") / 60, ec.codes_get_long(g, "endStep") / 60
                ec.codes_set(g, "missingValue", 1e20)
                v = ec.codes_get_values(g); v[v > 1e19] = np.nan
                la = lo = None
                if coord:
                    la = ec.codes_get_array(g, "latitudes"); lo = ec.codes_get_array(g, "longitudes")
                    lo = np.where(lo > 180, lo - 360, lo); coord = False
                out.append((a, b, v, la, lo))
            finally: ec.codes_release(g)
    if not out: raise ValueError("file GRIB vuoto")
    return out

class Punti:
    """Porta i valori di una griglia qualsiasi, anche triangolare, su quella della carta."""
    def __init__(s, lat, lon, margine=0.45):
        s.i = np.where((lat > LAT0-margine) & (lat < LAT1+margine) & (lon > LON0-margine) & (lon < LON1+margine))[0]
        if len(s.i) < 4: raise ValueError("il modello non copre la zona")
        k = math.cos(math.radians(44)); t = Delaunay(np.c_[lon[s.i]*k, lat[s.i]])
        q = np.c_[GLON.ravel()*k, GLAT.ravel()]; n = t.find_simplex(q)
        m = t.transform[n]; b = np.einsum("nij,nj->ni", m[:, :2], q - m[:, 2])
        s.v, s.w, s.fuori = t.simplices[n], np.c_[b, 1-b.sum(1)], n < 0
    def __call__(s, val):
        r = (val[s.i][s.v] * s.w).sum(1); r[s.fuori] = np.nan
        return r.reshape(NY, NX).astype("float32")


# ---------- rilievo ----------
def rilievo(lon=GLON, lat=GLAT, z=9, nome="calcolo"):
    """Quota vera sui punti richiesti. Si scarica una volta sola, poi resta in dati/."""
    from PIL import Image; import io
    from scipy.ndimage import map_coordinates
    f = os.path.join(QUI, "dati", f"rilievo-{nome}.npy")
    if os.path.exists(f):
        h = np.load(f)
        if h.shape == lon.shape: return h
    n = 2**z; X = (lon+180)/360*n; Y = (1-np.arcsinh(np.tan(np.radians(lat)))/np.pi)/2*n
    x0, x1, y0, y1 = int(X.min()), int(X.max())+1, int(Y.min()), int(Y.max())+1
    M = np.zeros(((y1-y0+1)*256, (x1-x0+1)*256), "float32")
    def pezzo(c):
        x, y = c; p = np.asarray(Image.open(io.BytesIO(scarica(f"{DEM}/{z}/{x}/{y}.png"))).convert("RGB"), float)
        M[(y-y0)*256:(y-y0+1)*256, (x-x0)*256:(x-x0+1)*256] = p[..., 0]*256+p[..., 1]+p[..., 2]/256-32768
    with ThreadPoolExecutor(6) as ex: list(ex.map(pezzo, [(x, y) for x in range(x0, x1+1) for y in range(y0, y1+1)]))
    h = np.maximum(map_coordinates(M, [(Y-y0)*256-.5, (X-x0)*256-.5], order=1), 0).astype("float32")
    np.save(f, h); return h


# ---------- modelli: ognuno restituisce {ora_utc: (pioggia cumulata mm, T, Td)} e quota del modello ----------
def corsa(nome, ora, fine, prova):
    m = MODELLI[nome]; t = ora.replace(minute=0, second=0, microsecond=0)
    for _ in range(40):
        if t.hour in m["corse"]:
            ult = min(m["max"], math.ceil((fine-t).total_seconds()/3600))
            if ult > 0 and prova(t, ult): return t, ult
        t -= timedelta(hours=1)
    raise FileNotFoundError(nome + ": nessuna corsa disponibile")

VENTO = {}                                   # {modello: {ora_utc: (raffica, u, v) in km/h}}, su un punto ogni 660 m circa
sotto = lambda x: x[::2, ::2]*3.6
def intera(x):
    """Riporta un campo di vento sulla griglia completa."""
    from scipy.ndimage import map_coordinates
    i, j = np.mgrid[:NY, :NX]/2.0; return map_coordinates(x, [i, j], order=1, mode="nearest").astype("float32")

def dwd(nome, ora, ini, fine):
    sigla = nome.lower()
    u = lambda p, t, h: f"{DWD}/{sigla}/p/{p}/r/{t:%Y-%m-%dT%H}%3A00/s/PT{h:03d}H00M.grib2"
    t0, ult = corsa(nome, ora, fine, lambda t, h: all(esiste(u(p, t, h)) for p in ("TOT_PREC", "T_2M", "TD_2M")))
    uno = lambda p, h=0: messaggi(scarica(u(p, t0, h)))
    P = Punti(uno("CLAT")[0][2], uno("CLON")[0][2])
    hs = P(uno("HSURF")[0][2])
    pr = max(0, int((ini-t0).total_seconds()//3600))
    passo = lambda h: 1 if h <= 78 else 3
    ore = [h for h in range(pr, ult+1) if h % passo(h) == 0]
    def leggi(h):
        if h == 0: p = np.zeros((NY, NX))
        else:
            c = [x for x in uno("TOT_PREC", h) if x[0] == 0 and abs(x[1]-h) < .01]
            if not c: raise ValueError(f"{nome}: pioggia cumulata assente a +{h}h")
            p = P(c[0][2])
        if h:
            try: vento[t0+timedelta(hours=h)] = tuple(sotto(P(uno(x, h)[-1][2])) for x in ("VMAX_10M", "U_10M", "V_10M"))
            except Exception as e: print(f"  {nome}: vento assente a +{h}h ({type(e).__name__})", flush=True)
        return t0+timedelta(hours=h), (p, P(uno("T_2M", h)[0][2])-273.15, P(uno("TD_2M", h)[0][2])-273.15)
    vento = VENTO[nome] = {}
    with ThreadPoolExecutor(8) as ex: return dict(ex.map(leggi, ore)), hs, t0

def icon2i(nome, ora, ini, fine):
    u = lambda p, t, l: f"{HUB}/{t:%Y%m%d%H}/{p}/ICON_2I_SURFACE_PRESSURE_LEVELS_{t:%Y%m%d%H}_{l}.grib"
    S, A = "surface-0", "heightAboveGround-2"
    t0, ult = corsa(nome, ora, fine, lambda t, h: all(esiste(u(*x)) for x in (("TOT_PREC", t, S), ("T_2M", t, A), ("TD_2M", t, A))))
    hsm = messaggi(scarica(u("HSURF", t0, S)), True)[0]
    P = Punti(hsm[3], hsm[4]); hs = P(hsm[2]); campi = []; pr = int((ini-t0).total_seconds()//3600)
    for p, l in (("TOT_PREC", S), ("T_2M", A), ("TD_2M", A)):
        campi.append({round(b): P(v) for a, b, v, *_ in messaggi(scarica(u(p, t0, l))) if b >= pr and (p != "TOT_PREC" or a == 0)})
    campi[0].setdefault(0, np.zeros((NY, NX)))
    try:
        v = [{round(b): sotto(P(x)) for a, b, x, *_ in messaggi(scarica(u(p, t0, "heightAboveGround-10"))) if b >= max(pr, 1)} for p in ("VMAX_10M", "U_10M", "V_10M")]
        VENTO[nome] = {t0+timedelta(hours=h): tuple(x[h] for x in v) for h in sorted(set(v[0]) & set(v[1]) & set(v[2]))}
    except Exception as e: print(f"  {nome}: vento assente ({type(e).__name__}: {e})", flush=True)
    return {t0+timedelta(hours=h): (campi[0][h], campi[1][h]-273.15, campi[2][h]-273.15)
            for h in sorted(set(campi[0]) & set(campi[1]) & set(campi[2]))}, hs, t0

def ecmwf(nome, ora, ini, fine):
    u = lambda t, h, e: f"{ECM}/{t:%Y%m%d}/{t:%H}z/ifs/0p25/oper/{t:%Y%m%d%H}0000-{h}h-oper-fc.{e}"
    su3 = lambda h: min(144, math.ceil(h/3)*3)
    t0, ult = corsa(nome, ora, fine, lambda t, h: esiste(u(t, su3(h), "index")))
    pr = max(0, int((ini-t0).total_seconds()//10800)*3); P = None; out = {}; vento = VENTO[nome] = {}
    for h in range(pr, su3(ult)+1, 3):
        righe = [json.loads(r) for r in scarica(u(t0, h, "index")).decode().splitlines() if r.strip()]
        c = {}
        for p in ("2t", "2d") + (("tp", "10fg", "10u", "10v") if h else ()):
            r = next((x for x in righe if x["param"] == p and x["levtype"] == "sfc"), None)
            if r is None and p.startswith("10"): continue
            m = messaggi(scarica(u(t0, h, "grib2"), (r["_offset"], r["_offset"]+r["_length"]-1)), P is None)[0]
            if P is None: P = Punti(m[3], m[4])
            c[p] = P(m[2])
        if {"10fg", "10u", "10v"} <= set(c): vento[t0+timedelta(hours=h)] = tuple(sotto(c[x]) for x in ("10fg", "10u", "10v"))
        out[t0+timedelta(hours=h)] = (c["tp"]*1000 if h else np.zeros((NY, NX)), c["2t"]-273.15, c["2d"]-273.15)
    # la quota del modello a 0,25 gradi si approssima con il rilievo vero smussato
    from scipy.ndimage import gaussian_filter
    return out, gaussian_filter(rilievo(), (28, 20), mode="nearest"), t0

LETTORI = {"ICON-2I": icon2i, "ICON-D2": dwd, "ICON-EU": dwd, "ECMWF": ecmwf}


# ---------- fisica ----------
def bulbo_umido(T, Td):
    """Stull (2011), dalla temperatura e dal punto di rugiada."""
    e = lambda x: np.exp(17.625*x/(243.04+x))
    U = np.clip(100*e(np.minimum(Td, T))/e(T), 5, 99.9)
    w = (T*np.arctan(.151977*np.sqrt(U+8.313659)) + np.arctan(T+U) - np.arctan(U-1.676331)
         + .00391838*U**1.5*np.arctan(.023101*U) - 4.686035)
    return np.minimum(w, T)

def neve_cm(mm, Tw):
    """cm di neve fresca: quota nevosa dal bulbo umido, cm per mm variabili con la temperatura."""
    fraz = np.clip((TW_PIOGGIA-Tw)/(TW_PIOGGIA-TW_NEVE), 0, 1)
    return mm*fraz*np.interp(Tw, [-8, -4, -1, 0, .6, 1.4], [1.4, 1.25, 1.0, .85, .55, .3])

def al_tempo(campi, t):
    """Interpola nel tempo; None dove il modello non arriva."""
    tt = sorted(campi)
    if t < tt[0] or t > tt[-1]: return None
    b = next(x for x in tt if x >= t); a = max(x for x in tt if x <= t)
    f = 0 if a == b else (t-a)/(b-a)
    return tuple(x+(y-x)*f for x, y in zip(campi[a], campi[b]))

def ora_modello(campi, hs, h, t, corr=None):
    """Pioggia e bulbo umido dell'ora che inizia in t, alla quota vera."""
    x, y = al_tempo(campi, t), al_tempo(campi, t+timedelta(hours=1))
    if x is None or y is None: return None
    T = (x[1]+y[1])/2-G_T*(h-hs); Td = (x[2]+y[2])/2-G_TD*(h-hs)
    if corr:                                  # misure della rete, sempre meno influenti col passare delle ore
        dT, dD, durata, t_oss = corr; f = np.exp(-max((t-t_oss).total_seconds()/3600+.5, 0)/durata); T = T+dT*f; Td = np.minimum(Td+dD*f, T)
    return np.maximum(y[0]-x[0], 0), bulbo_umido(T, Td)

VAR = [(dt, fp, a*b) for dt, a in ((-.7, .25), (0, .5), (.7, .25)) for fp, b in ((.75, .25), (1, .5), (1.25, .25))]
SOGLIE = dict(neve=(5, 10, 20), pioggia=(10, 20, 50), vento=(50, 60, 75, 90))

def scenari(mm, q, soglie):
    """Limite basso e alto (10 e 90 per cento) e probabilita' di superare le soglie."""
    o = np.argsort(mm, 0); so = np.take_along_axis(mm, o, 0); cum = np.cumsum(np.take_along_axis(q, o, 0), 0, dtype="float32")
    p = lambda c: np.take_along_axis(so, (cum >= c-1e-5).argmax(0)[None], 0)[0]
    return dict(media=np.einsum("iyx,iyx->yx", q, mm), basso=p(.1), alto=p(.9), prob={s: 100*np.einsum("iyx,iyx->yx", q, (mm >= s).astype("float32")) for s in soglie})

def sfuma(campi, ini, ore):
    """Peso 0-1 nello spazio: un modello che finisce dentro la mappa si spegne gradualmente negli ultimi 15 km."""
    from scipy.ndimage import distance_transform_edt
    v = np.all([np.isfinite(c[1]) for c in campi.values()], 0); return np.ones((NY, NX)) if v.all() else np.clip(distance_transform_edt(v)/45, 0, 1)

def fondi(mod, h, ini, ore, corr={}):
    """mod = {nome: (campi, quota_modello)}. Restituisce fasce di 3 ore (valori attesi) e totali con gli scenari."""
    nomi = list(mod); M = len(nomi); W = np.stack([MODELLI[n]["peso"]*sfuma(mod[n][0], ini, ore) for n in nomi]).astype("float32")
    if not (W.sum(0) > 0).all(): raise RuntimeError("zone senza alcun modello")
    W /= W.sum(0); pv = np.array([v[2] for v in VAR], "float32"); pw = (W[:, None]*pv[:, None, None]).reshape(-1, NY, NX)
    fp3, pp3 = np.array([.75, 1, 1.25], "float32"), np.array([.25, .5, .25], "float32"); pp = (W[:, None]*pp3[:, None, None]).reshape(-1, NY, NX)
    F = np.zeros; n3 = ore//3; fasce = dict(neve=F((n3, NY, NX), "float32"), pioggia=F((n3, NY, NX), "float32"), qn=F((n3, NY, NX), "float32"), qd=F((n3, NY, NX), "float32"))
    tn, tp, totali = F((M, len(VAR), NY, NX), "float32"), F((M, NY, NX), "float32"), {}
    for k in range(ore):
        ser = [ora_modello(*mod[n], h, ini+timedelta(hours=k), corr.get(n)) for n in nomi]; ok = [i for i, s in enumerate(ser) if s is not None]
        if not ok: raise RuntimeError(f"nessun modello copre l'ora {k}")
        p = W[ok]/np.maximum(W[ok].sum(0), 1e-9); mm_m = sum(q*np.nan_to_num(ser[i][0]) for q, i in zip(p, ok)); tw_m = sum(q*np.nan_to_num(ser[i][1]) for q, i in zip(p, ok)); b = k//3
        for i in range(M):                    # dove un modello finisce, continua con la media degli altri
            mm, tw = ser[i] if i in ok else (mm_m, tw_m); v = np.isfinite(mm) & np.isfinite(tw); mm, tw = np.where(v, mm, mm_m), np.where(v, tw, tw_m); tp[i] += mm; fasce["pioggia"][b] += W[i]*mm
            for dt in (-.7, 0, .7):           # la neve e' proporzionale ai mm: basta calcolarla per le tre temperature
                x = neve_cm(mm, tw+dt).astype("float32")
                for j, (d, fp, w) in enumerate(VAR):
                    if d == dt: tn[i, j] += fp*x; fasce["neve"][b] += W[i]*w*fp*x
        peso = np.where(mm_m > .1, mm_m, 0); fasce["qn"][b] += peso*(h+(tw_m-.8)/G_TW); fasce["qd"][b] += peso   # quota dove il bulbo umido vale 0,8
        if (k+1) % 24 == 0 or k+1 == ore:
            totali[k+1] = dict(neve=scenari(tn.reshape(-1, NY, NX), pw, SOGLIE["neve"]), pioggia=scenari((tp[:, None]*fp3[:, None, None]).reshape(-1, NY, NX), pp, SOGLIE["pioggia"]),
                               per_modello={n: dict(neve=tn[i, 4].copy(), pioggia=tp[i].copy()) for i, n in enumerate(nomi)})
    return dict(fasce=fasce, totali=totali)


def fondi_vento(nomi, mod, ini, ore):
    """Raffica massima e direzione media per fasce di 3 ore, totali con gli scenari. None se manca a tutti i modelli."""
    nomi = [n for n in nomi if VENTO.get(n)]
    if not nomi: return None
    M = len(nomi); f = VENTO[nomi[0]]; Y, X = next(iter(f.values()))[0].shape
    W = np.stack([MODELLI[n]["peso"]*sfuma(mod[n][0], ini, ore)[::2, ::2] for n in nomi]).astype("float32"); W /= np.maximum(W.sum(0), 1e-9)
    n3 = ore//3; G, UU, VV = (np.zeros((n3, Y, X), "float32") for _ in range(3)); mx, tot = np.zeros((M, Y, X), "float32"), {}; fasc = np.zeros((M, Y, X), "float32")
    fp, pf = np.array([.85, 1, 1.15], "float32"), np.array([.25, .5, .25], "float32"); q = (W[:, None]*pf[:, None, None]).reshape(-1, Y, X)
    for k in range(ore):
        t = ini+timedelta(hours=k+1); ser = []
        for n in nomi:                        # la raffica scritta a fine passo vale per tutto il passo
            s = min((x for x in VENTO[n] if x >= t), default=None); ser.append(VENTO[n][s] if s is not None and s-t < timedelta(hours=3) else None)
        ok = [i for i, s in enumerate(ser) if s is not None]
        if not ok: return None
        p = np.stack([W[i]*np.isfinite(ser[i][0]) for i in ok]); p /= np.maximum(p.sum(0), 1e-9)
        g, u, v = (sum(a*np.nan_to_num(ser[i][c]) for a, i in zip(p, ok)) for c in range(3))
        if k % 3 == 0: fasc[:] = 0
        for i in range(M): x = ser[i][0] if i in ok else g; x = np.where(np.isfinite(x), x, g); fasc[i] = np.maximum(fasc[i], x); mx[i] = np.maximum(mx[i], x)
        b = k//3; UU[b] += u/3; VV[b] += v/3
        if k % 3 == 2: G[b] = (W*fasc).sum(0)
        if (k+1) % 24 == 0 or k+1 == ore:
            s = scenari((mx[:, None]*fp[:, None, None]).reshape(-1, Y, X), q, SOGLIE["vento"]); s = {a: {c: intera(d) for c, d in b.items()} if a == "prob" else intera(b) for a, b in s.items()}
            tot[k+1] = s, {n: intera(mx[i]) for i, n in enumerate(nomi)}
    return dict(raffica=np.stack([intera(x) for x in G]), u=UU, v=VV, totali=tot)

def sezione(mod, h, A=(44.06, 12.566), B=(43.7882, 12.0699), n=160):
    """Profilo da Rimini a Monte Fumaiolo: rilievo vero e rilievo visto da ogni modello."""
    la, lo = np.linspace(A[0], B[0], n), np.linspace(A[1], B[1], n); i, j = np.rint((la-LAT0)/(LAT1-LAT0)*(NY-1)).astype(int), np.rint((lo-LON0)/(LON1-LON0)*(NX-1)).astype(int)
    r = lambda x: [None if not np.isfinite(v) else int(round(float(v))) for v in x[i, j]]
    return dict(da="Rimini", a="Monte Fumaiolo", km=round(math.hypot((A[0]-B[0])*111.2, (A[1]-B[1])*80.2), 1), vero=r(h), modelli={m: r(hs) for m, (_, hs) in mod.items()}), (i, j)

def calcola(ini, ore, ora=None):
    ora = ora or datetime.now(timezone.utc); ini_l = min(ini, ora.replace(minute=0, second=0, microsecond=0)-timedelta(hours=1)); fine = ini+timedelta(hours=ore); h = rilievo(); mod, corse = {}, {}
    for n, f in LETTORI.items():
        try:
            c, hs, t0 = f(n, ora, ini_l, fine)
            if sum(ini <= t <= fine for t in c) < 2: raise ValueError("fuori dalla finestra richiesta")
            mod[n] = (c, hs); corse[n] = t0; print(f"  {n}: corsa {t0:%d/%m %H}Z", flush=True)
        except Exception as e: print(f"  {n}: SALTATO ({type(e).__name__}: {e})", flush=True)
    if len(mod) < 2: raise SystemExit("Meno di 2 modelli disponibili: carta non prodotta.")
    corr, ver = {}, dict(usata=False)
    try:
        import rete
        dentro = lambda la, lo: LAT0 < la < LAT1 and LON0 < lo < LON1
        def qv(la, lo):
            i, j = int((la-LAT0)/(LAT1-LAT0)*(NY-1)), int((lo-LON0)/(LON1-LON0)*(NX-1)); return h[i:i+2, j:j+2].mean()
        perche = []
        for fonte, url, prepara in (("rete MeteoMarreno", rete.URL, lambda x: x), ("Arpae Emilia-Romagna", rete.ARPAE, rete.da_arpae)):
            try:
                S, scarti = rete.leggi(prepara(scarica(url)), ora, qv, dentro)
                if len(S) < 30: raise ValueError(f"solo {len(S)} stazioni utili")
                break
            except Exception as e: perche.append(f"{fonte}: {type(e).__name__}: {e}"); S = None
        if S is None: raise ValueError("; ".join(perche))
        c, durata, t, v = rete.analisi(S, mod, h, GLON, GLAT, al_tempo, G_T, G_TD); ver = dict(v, usata=c is not None, scarti=scarti, fonte=fonte, tentativi=perche)
        if c: corr = {n: (*x, durata, t) for n, x in c.items()}
        print("  stazioni:", json.dumps(ver), flush=True)
    except Exception as e: ver["motivo"] = f"{type(e).__name__}: {e}"; print("  stazioni: NON USATA", ver["motivo"], flush=True)
    r = fondi(mod, h, ini, ore, corr); r["rete"] = ver; w = fondi_vento(list(mod), mod, ini, ore)
    r["sezione"], ij = sezione(mod, h); r["sezione"]["neve"] = [round(float(x), 1) for x in max(r["totali"].items())[1]["neve"]["media"][ij]]
    if w:
        r["fasce"].update(vento=w["raffica"], u=w["u"], v=w["v"])
        for b, (s, pm) in w["totali"].items(): r["totali"][b]["vento"] = s; [r["totali"][b]["per_modello"][n].update(vento=x) for n, x in pm.items()]
    else: print("  vento: NON DISPONIBILE, carte del vento saltate", flush=True)
    return r, h, corse


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--inizio"); a.add_argument("--ore", type=int, default=72); a.add_argument("--uscita", default="uscita")
    a = a.parse_args(); adesso = datetime.now(timezone.utc)
    if a.ore % 3 or not 3 <= a.ore <= 72: raise SystemExit("--ore deve essere un multiplo di 3, fino a 72")
    ini = datetime.fromisoformat(a.inizio).replace(tzinfo=timezone.utc) if a.inizio else adesso.replace(hour=adesso.hour//3*3, minute=0, second=0, microsecond=0)+timedelta(hours=3)
    from disegno import scrivi
    r, h, corse = calcola(ini, a.ore); scrivi(r, corse, ini, a.ore, a.uscita)
