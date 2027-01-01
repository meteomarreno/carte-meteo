"""Prova completa senza rete: al posto dei server risponde questo file, con GRIB e rilievo INVENTATI."""
import io, json, re, os, shutil
from datetime import datetime, timedelta, timezone
import numpy as np, eccodes as ec
from PIL import Image
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import gaussian_filter, map_coordinates
import carte as cn
U = timezone.utc; ORA = datetime(2027, 1, 1, 13, 30, tzinfo=U); INI = datetime(2027, 1, 2, 3, tzinfo=U)
# rilievo approssimato da quote note + rugosita' casuale
Q = np.array([(44.06,12.57,3),(44.0,12.66,5),(43.96,12.74,5),(44.42,12.2,2),(44.2,12.4,2),(44.14,12.24,40),(44.22,12.04,30),(44.29,11.88,30),(44.35,11.71,45),(44.45,11.5,45),(44.06,12.45,35),
(43.995,12.425,80),(43.936,12.447,650),(43.896,12.344,560),(43.894,12.289,290),(43.818,12.266,620),(43.805,12.32,1380),(43.781,12.339,770),(43.791,12.155,640),(43.787,12.071,1380),(43.837,11.961,520),
(43.87,11.7,1620),(43.873,11.745,1100),(43.95,11.65,1050),(44.05,11.6,900),(44.1,11.45,950),(43.726,12.636,400),(43.67,12.4,550),(43.62,12.25,850),(43.57,12.1,330),(43.58,11.85,300),(43.72,11.7,550),(43.85,11.45,300),
(43.95,11.4,250),(43.919,12.143,260),(44.158,11.793,200),(44.1,12.0,260),(44.0,12.05,420),(43.95,11.95,620),(44.05,11.85,480),(44.2,11.65,350),(43.85,12.6,300),(43.9,12.75,120),(43.9,12.9,10),(43.7,12.85,200),(43.6,12.7,450),(43.55,12.5,700),(43.75,13.0,60),(43.65,13.1,90),(44.0,12.25,250),(44.5,11.9,5),
(45.05,9.69,60),(44.8,10.33,55),(44.7,10.63,58),(44.65,10.92,35),(44.49,11.34,54),(44.84,11.62,9),(45.15,10.8,20),(45.2,9.2,75),(45.2,12.2,1),(44.9,12.3,1),(44.85,11.0,18),(44.95,10.2,40),(44.95,9.45,200),(44.77,9.39,280),
(44.63,9.49,1700),(44.65,9.7,1000),(44.8,9.75,350),(44.51,9.99,850),(44.45,9.85,1500),(44.36,10.1,1800),(44.43,10.4,700),(44.2,10.37,2050),(44.19,10.7,2150),(44.23,10.77,1000),(44.155,10.976,350),(44.12,10.82,1900),(44.27,11.32,700),(44.45,10.75,350),(44.55,10.5,300),(44.35,11.05,500),
(44.6,10.2,450),(44.3,9.4,200),(44.1,9.85,20),(44.0,10.2,20),(44.1,10.3,1300),(43.9,10.5,30),(43.95,10.9,60),(43.78,11.2,60),(43.6,10.6,40),(43.6,11.2,300),(44.5,9.1,700),(44.9,9.1,300),(44.05,11.15,500)])
rbf = RBFInterpolator(Q[:, [1, 0]], Q[:, 2], kernel="linear", smoothing=.0); rng = np.random.default_rng(3)
RR = rng.normal(size=(1100, 1400)); rugo = sum(a*(1-2*np.abs(x/x.std())) for s, a in ((16, .5), (8, .3), (4, .15)) for x in [gaussian_filter(RR, s)])
def quota(la, lo):
    la, lo = np.asarray(la, float), np.asarray(lo, float); g = np.maximum(rbf(np.c_[lo.ravel(), la.ravel()]).reshape(la.shape), 0)
    r = map_coordinates(rugo, [(la-42.8)*360, (lo-8.6)*260], order=1, mode="reflect"); mare = la > 44.06-(lo-12.57)*.62+np.where(lo < 12.57, (12.57-lo)*.55, 0)
    return np.where(mare & (lo > 12.25), 0, np.maximum(g+r*.28*g, 0))
# atmosfera finta: fronte che entra da NO, aria fredda in arrivo
SCARTO = {"2i": (0, 1.0), "icon-d2": (-.4, 1.12), "icon-eu": (.5, .85), "ec": (.9, .8)}
def stato(chi, t, la, lo, hs):
    dt, fp = SCARTO[chi]; x = (t-INI).total_seconds()/3600
    T = 9.5-7.5/(1+np.exp(-(x-16)/4))-3*(la-43.9)+dt-.0064*hs; f = .5*(1+np.tanh((x-24)/8))
    return 273.15+T, 273.15+T-1.0, fp*(22+.018*np.minimum(hs, 1300)-8*(la-44))*f
def grib(val, a, b, griglia):
    g = ec.codes_grib_new_from_samples("GRIB2")
    if griglia == "tri":
        ec.codes_set(g, "gridDefinitionTemplateNumber", 101); ec.codes_set(g, "numberOfDataPoints", len(val)); ec.codes_set(g, "numberOfValues", len(val))
    else:
        la0, la1, dla, lo0, lo1, dlo, nj, ni = griglia
        for k, v in dict(Ni=ni, Nj=nj, latitudeOfFirstGridPointInDegrees=la0, latitudeOfLastGridPointInDegrees=la1, longitudeOfFirstGridPointInDegrees=lo0, longitudeOfLastGridPointInDegrees=lo1,
                         iDirectionIncrementInDegrees=dlo, jDirectionIncrementInDegrees=dla, jScansPositively=int(la1 > la0)).items(): ec.codes_set(g, k, v)
    if a != b: ec.codes_set(g, "productDefinitionTemplateNumber", 8); ec.codes_set(g, "stepRange", f"{a}-{b}")
    else: ec.codes_set(g, "forecastTime", b)
    ec.codes_set(g, "bitsPerValue", 16); ec.codes_set_values(g, np.asarray(val, float).ravel()); m = ec.codes_get_message(g); ec.codes_release(g); return m
def reg(la, lo): return (la[0], la[-1], abs(la[1]-la[0]), lo[0], lo[-1], lo[1]-lo[0], len(la), len(lo))
TRI = {k: (rng.uniform(43.0 if k == "icon-eu" else 43.66, 45.8, n), rng.uniform(8.5, 13.7, n)) for k, n in (("icon-d2", 24000), ("icon-eu", 3600))}
HT = {k: gaussian_filter(quota(*np.meshgrid(np.linspace(42.9, 45.8, 290), np.linspace(8.4, 13.8, 380), indexing="ij")), s) for k, s in (("icon-d2", 2), ("2i", 2), ("icon-eu", 5), ("ec", 14))}
def hmod(k, la, lo): return map_coordinates(HT[k], [(la-42.9)/2.9*289, (lo-8.4)/5.4*379], order=1, mode="nearest")
LA2, LO2 = np.round(np.arange(42.9, 45.71, .02), 3), np.round(np.arange(8.5, 13.8, .025), 3); LAE, LOE = np.arange(46.5, 41.9, -.25), np.arange(8, 15.1, .25)
visti = []
def finto(url, intervallo=None, tentativi=3):
    visti.append(url); d = crea(url); return d[intervallo[0]:intervallo[1]+1] if intervallo else d
memo = {}
def crea(url):
    if url not in memo: memo[url] = _crea(url)
    return memo[url]
def _crea(url):
    if m := re.search(r"terrarium/(\d+)/(\d+)/(\d+)\.png$", url):
        z, x, y = map(int, m.groups()); n = 2**z; X, Y = np.meshgrid(x+(np.arange(256)+.5)/256, y+(np.arange(256)+.5)/256)
        h = quota(np.degrees(np.arctan(np.sinh(np.pi*(1-2*Y/n)))), X/n*360-180)+32768; i = h.astype(int)
        b = io.BytesIO(); Image.fromarray(np.dstack([i//256, i % 256, ((h-i)*256).astype(int)]).astype("uint8")).save(b, "PNG"); return b.getvalue()
    if m := re.match(cn.DWD+r"/(icon-\w+)/p/(\w+)/r/([\dT-]+)%3A00/s/PT(\d{3})H00M\.grib2$", url):
        k, p, t, s = m.groups(); t0 = datetime.strptime(t, "%Y-%m-%dT%H").replace(tzinfo=U); s = int(s); la, lo = TRI[k]
        if t0 > ORA-timedelta(hours=1.5 if k == "icon-d2" else 4): raise FileNotFoundError(url)
        if p in ("CLAT", "CLON"): return grib(la if p == "CLAT" else lo, 0, 0, "tri")
        hs = hmod(k, la, lo)
        if p == "HSURF": return grib(hs, 0, 0, "tri")
        T, D, P = stato(k, t0+timedelta(hours=s), la, lo, hs)
        return grib(P, 0, s, "tri") if p == "TOT_PREC" else grib(T if p == "T_2M" else D, s, s, "tri")
    if m := re.match(cn.HUB+r"/(\d{10})/(\w+)/ICON_2I_SURFACE_PRESSURE_LEVELS_(\d{10})_(surface-0|heightAboveGround-2)\.grib$", url):
        t, p, t2, l = m.groups(); assert t == t2 and (l[0] == "s") == (p in ("TOT_PREC", "HSURF")); t0 = datetime.strptime(t, "%Y%m%d%H").replace(tzinfo=U)
        if t0 > ORA-timedelta(hours=2.5): raise FileNotFoundError(url)
        la, lo = np.meshgrid(LA2, LO2, indexing="ij"); hs = hmod("2i", la, lo); G = reg(LA2, LO2)
        if p == "HSURF": return grib(hs, 0, 0, G)
        out = b""
        for s in range(73):
            T, D, P = stato("2i", t0+timedelta(hours=s), la, lo, hs); out += (grib(P, 0, s, G) if s else grib(P*0, 0, 0, G)) if p == "TOT_PREC" else grib(T if p == "T_2M" else D, s, s, G)
        return out
    if m := re.match(cn.ECM+r"/(\d{8})/(\d\d)z/ifs/0p25/oper/(\d{14})-(\d+)h-oper-fc\.(index|grib2)$", url):
        g, hh, _, s, e = m.groups(); t0 = datetime.strptime(g+hh, "%Y%m%d%H").replace(tzinfo=U); s = int(s)
        if t0 > ORA-timedelta(hours=8) or s % 3: raise FileNotFoundError(url)
        la, lo = np.meshgrid(LAE, LOE, indexing="ij"); T, D, P = stato("ec", t0+timedelta(hours=s), la, lo, hmod("ec", la, lo)); G = reg(LAE, LOE); pos = 0; righe = []; dati = b""
        for p, x in (("2t", grib(T, s, s, G)), ("tp", grib(P/1000, 0, s, G) if s else None), ("2d", grib(D, s, s, G))):
            if x: righe.append(json.dumps(dict(param=p, levtype="sfc", _offset=len(dati), _length=len(x)))); dati += x
        return "\n".join(righe).encode() if e == "index" else dati
    if url.endswith("realtime.jsonl"):
        R = []
        for x in STAZ:
            for mi in (0, 15):
                if x["t"] is None: continue
                v = lambda k, y: {k: {"v": y}}
                R.append(json.dumps(dict(data=[dict(vars={**v("B05001", x["lat"]), **v("B06001", x["lon"]), **v("B07030", x["alt"]), **v("B04001", 2027), **v("B04002", 1), **v("B04003", 1), **v("B04004", 13 if x["obs"][11:13] == "13" else 9), **v("B04005", mi)}),
                    dict(timerange=[254, 0, 0], level=[103, 2000, None, None], vars={**v("B12101", x["t"]+273.15+(5 if mi == 0 else 0)), **v("B13003", 93)}), dict(timerange=[254, 0, 0], level=[103, 10000, None, None], vars=v("B11002", x["w"]/3.6)), dict(timerange=[3, 0, 3600], level=[103, 2000, None, None], vars=v("B12101", 999))])))
        return "\n".join(R+["riga rotta"]).encode()
    if url.endswith("stations-proxy.php"): return json.dumps(dict(stations=STAZ)).encode()
    raise AssertionError("indirizzo inatteso: "+url)
def cusc(la, lo, z): return -6*np.clip((11.6-lo)/.8, 0, 1)*np.clip((260-z)/120, 0, 1)
def _staz():
    r = np.random.default_rng(8); la, lo = r.uniform(43.6, 45.1, 900), r.uniform(9.1, 13, 900); z = quota(la, lo); k = z > 0; la, lo, z = la[k][:420], lo[k][:420], z[k][:420]; out = []
    T = stato("2i", ORA, la, lo, z)[0]-273.15-.6+cusc(la, lo, z)+r.normal(0, .5, len(z))
    for i in range(len(z)): out.append(dict(n=f"s{i}", lat=la[i], lon=lo[i], alt=round(z[i]), t=round(T[i], 1), dp=round(T[i]-1, 1), w=3 if lo[i] < 11.6 else 15, obs="2027-01-01T13:15:00Z", src="arpae" if i % 2 else "mnw"))
    out[5]["alt"] += 600; out[9]["t"] += 12; out[20]["obs"] = "2027-01-01T09:00:00Z"; out[30]["t"] = None      # quattro stazioni guaste
    return out
STAZ = _staz()

def pulisci():   # il rilievo finto non deve mai restare
    for x in ("calcolo", "regione", "romagna"):
        if os.path.exists(f := os.path.join(cn.QUI, "dati", f"rilievo-{x}.npy")): os.remove(f)

if __name__ == "__main__":
    cn.scarica = finto; pulisci()
    import disegno; disegno.rilievo.__globals__["scarica"] = finto
    try:
        r, h, corse = cn.calcola(INI, 72, ORA); f, tot = r["fasce"], r["totali"]
        assert set(corse) == set(cn.MODELLI) and list(tot) == [24, 48, 72], "manca qualcosa"
        for c in ("neve", "pioggia"):
            assert np.isfinite(f[c]).all() and (f[c] >= 0).all()
            for b, T in tot.items():          # le fasce sommate devono dare il totale
                e = np.abs(f[c][:b//3].sum(0)-T[c]["media"]).max(); assert e < .02, (c, b, e)
                assert (T[c]["basso"] <= T[c]["alto"]+1e-4).all(); s = sorted(T[c]["prob"]); assert (T[c]["prob"][s[-1]] <= T[c]["prob"][s[0]]+1e-3).all()
        fuso = f["neve"].sum(0)/np.maximum(f["pioggia"].sum(0), .1); assert fuso.max() < 1.6, fuso.max()
        v = r["rete"]; print("rete:", v); assert v["usata"] and v["errore_dopo"] < .7*v["errore_prima"] and v["scarti"]["quota"] >= 1 and v["scarti"]["vecchie"] == 1 and v["scartate_dai_vicini"] >= 1
        c, hs, t0 = cn.LETTORI["ICON-2I"]("ICON-2I", ORA, INI, INI+timedelta(hours=48)); t = INI+timedelta(hours=30)
        T, D, P = stato("2i", t, cn.GLAT, cn.GLON, hs)
        P = np.where(abs(hs-1300) > 400, P, np.nan)   # la pioggia finta ha uno spigolo a 1300 m: li' il confronto non vale
        print("errore max ICON-2I: pioggia %.2f mm, T %.2f" % (np.nanmax(abs(c[t][0]-P)), np.nanmax(abs(c[t][1]-T+273.15))))
        assert np.nanmax(abs(c[t][0]-P)) < 1 and np.nanmax(abs(c[t][1]-T+273.15)) < .3
        assert abs(cn.bulbo_umido(np.array(20.), np.array(9.27))-13.7) < .3 and abs(cn.bulbo_umido(np.array(0.), np.array(0.))) < .35
        # dove non c'e' cuscino la correzione deve spegnersi in fretta, dove c'e' deve durare
        import rete; S, _ = rete.leggi(finto(rete.URL), ORA, lambda a, o: float(quota(np.array([a]), np.array([o]))[0]), lambda a, o: True)
        C = rete.cuscino(S, np.array([45.0, 44.7, 44.1]), np.array([9.8, 10.6, 12.5]), np.array([50., 50., 10.])); print("cuscino Piacenza, Reggio, Rimini:", C.round(2)); assert C[0] > .6 and C[1] > .6 and C[2] < .1
        # dove ICON-D2 finisce non deve restare un gradino: il salto fra pixel vicini resta quello del resto della carta
        x = tot[48]["pioggia"]["media"]; k = int((43.68-cn.LAT0)/(cn.LAT1-cn.LAT0)*(cn.NY-1)); g = np.abs(np.diff(x, axis=0)).mean(1); print("gradino a sud %.3f, altrove %.3f" % (g[10:k].max(), np.median(g[k:]))); assert g[10:k].max() < 4*np.median(g[k:])
        # il sito risponde vuoto: si passa ad Arpae
        cn.scarica = lambda u, *a: b"" if "stations-proxy" in u else finto(u, *a)
        r2, *_ = cn.calcola(INI, 24, ORA); v = r2["rete"]; assert v["usata"] and v["fonte"].startswith("Arpae") and v["errore_dopo"] < 1, v
        cn.scarica = finto; del r2, c; disegno.scrivi(r, corse, INI, 72, "uscita-prova", demo=True); print("PROVA SUPERATA")
    finally: pulisci()
