"""Analisi in tempo reale con la rete MeteoMarreno: corregge i modelli con le misure, riconosce il cuscino freddo e si verifica da sola."""
import json
from datetime import datetime, timedelta, timezone
import numpy as np
URL = "https://www.meteomarreno.it/stations-proxy.php"
LH, LZ, SB = 28.0, 220.0, 2.2           # raggio d'influenza in km e in metri di quota, errore tipico del modello in gradi
SO = {"arpae": .7, "davis": .7}         # errore tipico della stazione (le altre 1,1)
km = lambda la, lo: np.c_[np.asarray(lo)*79.6, np.asarray(la)*111.2]

ARPAE = "https://dati-simc.arpae.it/opendata/osservati/meteo/realtime/realtime.jsonl"

def da_arpae(dati):
    """Riserva: dati ufficiali Arpae in tempo reale, portati nel formato della rete. Tiene l'ultima misura di ogni stazione."""
    ult = {}
    for r in dati.decode("utf-8", "replace").splitlines():
        try:
            D = json.loads(r)["data"]; a = {k: v["v"] for k, v in D[0]["vars"].items()}
            la, lo, z = (float(a[k]) for k in ("B05001", "B06001", "B07030")); q = datetime(*(int(a[k]) for k in ("B04001", "B04002", "B04003", "B04004", "B04005")), tzinfo=timezone.utc)
        except (ValueError, KeyError, IndexError, TypeError): continue
        m = {}
        for x in D[1:]:
            if x.get("timerange") == [254, 0, 0] and (x.get("level") or [0])[0] == 103: m.update({k: v.get("v") for k, v in x["vars"].items() if v.get("v") is not None})
        if "B12101" not in m: continue
        t = m["B12101"]-273.15; u = m.get("B13003"); w = m.get("B11002"); k = (round(la, 4), round(lo, 4))
        dp = None
        if u: g = np.log(min(max(u, 1), 100)/100)+17.625*t/(243.04+t); dp = float(243.04*g/(17.625-g))
        if k not in ult or q > ult[k][0]: ult[k] = (q, dict(lat=la, lon=lo, alt=z, t=t, dp=dp, w=None if w is None else w*3.6, obs=q.isoformat(), src="arpae"))
    return json.dumps(dict(stations=[v[1] for v in ult.values()]))

def leggi(dati, ora, quota_vera, dentro):
    """Stazioni utili: recenti, complete, plausibili e con una quota che torna con il rilievo."""
    S, scarti = [], dict(vecchie=0, quota=0, valori=0)
    for s in json.loads(dati)["stations"]:
        try: la, lo, z, t = (float(s[k]) for k in ("lat", "lon", "alt", "t")); q = datetime.fromisoformat(s["obs"].replace("Z", "+00:00"))
        except (TypeError, ValueError, KeyError): continue
        if not dentro(la, lo): continue
        if not timedelta(minutes=-10) <= ora-q <= timedelta(minutes=90): scarti["vecchie"] += 1; continue
        if abs(quota_vera(la, lo)-z) > 120: scarti["quota"] += 1; continue      # posizione o quota sbagliata
        if not -25 < t < 45: scarti["valori"] += 1; continue
        num = lambda k: float(s[k]) if isinstance(s.get(k), (int, float)) else np.nan
        S.append((la, lo, z, t, num("dp"), num("w"), SO.get(s.get("src"), 1.1), q.timestamp()))
    return np.array(S).reshape(-1, 8), scarti

def cov(a, za, b, zb):
    d2 = ((a[:, None]-b[None])**2).sum(-1); return np.exp(-d2/(2*LH**2)-(za[:, None]-zb[None])**2/(2*LZ**2))

def risolvi(D, xy, z, so):
    """Interpolazione ottimale. D = scarti osservato-modello, una colonna per modello. Errori di verifica: ogni stazione prevista senza usarla."""
    A = np.linalg.inv(SB**2*cov(xy, z, xy, z)+np.diag(so**2)); w = A@D; return w, w/np.diag(A)[:, None]

def controllo_vicini(D, xy, z):
    """Scarta la stazione che si discosta troppo dalle vicine a quota simile."""
    C = cov(xy, z, xy, z); np.fill_diagonal(C, 0); ok = np.ones(len(z), bool); m = D.mean(1)
    for i in range(len(z)):
        v = np.where(C[i] > .35)[0]
        if len(v) >= 3: md = np.median(m[v]); ok[i] = abs(m[i]-md) <= max(3.5, 4*1.48*np.median(abs(m[v]-md)))
    return ok

def cuscino(S, la, lo, h):
    """Indice 0-1 del cuscino freddo: pianura piu' fredda di quanto spetti rispetto alla collina vicina, con aria ferma."""
    xy, q = km(S[:, 0], S[:, 1]), km(la, lo); th = S[:, 3]+.0098*S[:, 2]; b, c = S[:, 2] < 130, (S[:, 2] > 230) & (S[:, 2] < 800)
    def media(sel, val, r):
        if sel.sum() < 3: return np.full(len(q), np.nan)
        w = np.exp(-((q[:, None]-xy[sel][None])**2).sum(-1)/(2*r*r)); s = w.sum(1); return np.where(s > .05, (w*val[sel]).sum(1)/np.maximum(s, 1e-9), np.nan)
    salto = media(c, th, 30)-media(b, th, 15); v = media(np.isfinite(S[:, 5]) & (S[:, 2] < 300), S[:, 5], 22)     # vento in km/h
    fermo = np.where(np.isfinite(v), np.clip((20-v)/12, 0, 1), .6)
    return np.where(np.isfinite(salto), np.clip((salto-2)/3, 0, 1)*fermo*np.clip((350-h)/200, 0, 1), 0)

def analisi(S, mod, h, GLON, GLAT, al_tempo, G_T, G_TD):
    """Restituisce {modello: (corr_T, corr_Td)}, durata della correzione in ore, istante e verifica. None se non migliora."""
    t = datetime.fromtimestamp(np.median(S[:, 7]), timezone.utc); nomi, B = [], []
    i = np.rint((S[:, 0]-GLAT[0, 0])/(GLAT[1, 0]-GLAT[0, 0])).astype(int); j = np.rint((S[:, 1]-GLON[0, 0])/(GLON[0, 1]-GLON[0, 0])).astype(int)
    for n, (campi, hs) in mod.items():
        x = al_tempo(campi, t)
        if x is not None: nomi.append(n); dz = S[:, 2]-hs[i, j]; B.append((x[1][i, j]-G_T*dz, x[2][i, j]-G_TD*dz))
    if not nomi: raise ValueError("nessun modello copre l'ora delle misure")
    for q in (0, 1):                          # dove un modello non arriva si usa la media degli altri, cosi' la stazione non si perde
        X = np.stack([b[q] for b in B], 1); n = np.isfinite(X).sum(1); mX = np.where(n > 0, np.nansum(X, 1)/np.maximum(n, 1), np.nan)
        for k, b in enumerate(B): B[k] = tuple(np.where(np.isfinite(b[q]), b[q], mX) if r == q else b[r] for r in (0, 1))
    DT = np.stack([S[:, 3]-b[0] for b in B], 1); ok = np.isfinite(DT).all(1); ok[ok] = controllo_vicini(DT[ok], km(S[ok, 0], S[ok, 1]), S[ok, 2])
    sporche = int((~ok).sum()); S, DT = S[ok], DT[ok]; B = [(a[ok], b[ok]) for a, b in B]; xy = km(S[:, 0], S[:, 1]); wT, eT = risolvi(DT, xy, S[:, 2], S[:, 6])
    r = lambda e: float(np.sqrt(np.mean(e**2))); ver = dict(ora=t.isoformat(), stazioni=len(S), scartate_dai_vicini=sporche, errore_prima=round(r(DT.mean(1)), 2), errore_dopo=round(r(eT.mean(1)), 2))
    if ver["errore_dopo"] > .97*ver["errore_prima"]: return None, None, t, ver
    u = np.isfinite(S[:, 4]); DD = np.stack([S[u, 4]-b[1][u] for b in B], 1); wD = risolvi(DD, xy[u], S[u, 2], S[u, 6]*1.5)[0] if u.sum() > 5 else None
    P, H = km(GLAT.ravel(), GLON.ravel()).astype("float32"), h.ravel().astype("float32"); T, D, C = np.zeros((P.shape[0], len(nomi)), "float32"), np.zeros((P.shape[0], len(nomi)), "float32"), np.zeros(P.shape[0], "float32")
    for a in range(0, len(H), 20000):
        s = slice(a, a+20000); K = SB**2*cov(P[s], H[s], xy.astype("float32"), S[:, 2].astype("float32")); T[s] = K@wT
        if wD is not None: D[s] = K[:, u]@wD
        C[s] = cuscino(S, GLAT.ravel()[s], GLON.ravel()[s], H[s])
    C = C.reshape(h.shape); durata = 5+11*C      # ore: il cuscino con aria ferma resiste di piu'
    ver["cuscino_max"] = round(float(C.max()), 2)
    return {n: (T[:, k].reshape(h.shape), D[:, k].reshape(h.shape)) for k, n in enumerate(nomi)}, durata, t, ver
