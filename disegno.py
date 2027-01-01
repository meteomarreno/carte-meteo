"""Grafica delle carte: 1080x1350, formato social. Per aggiungere una carta nuova basta una voce in CARTE."""
import json, os, shutil
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
from zoneinfo import ZoneInfo
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, LightSource
from matplotlib.path import Path
from matplotlib.patches import FancyBboxPatch
from scipy.ndimage import map_coordinates, gaussian_filter
from PIL import Image
from carte import GLON, GLAT, LON0, LON1, LAT0, LAT1, NX, NY, QUI, rilievo
plt.rcParams["font.family"] = ["Inter", "DejaVu Sans"]
NAVY, CARTA, ARANCIO, TESTO, TENUE = "#071520", "#0e2233", "#ff9d2e", "#f3f7fa", "#9db2c3"
FREDDI = ["#1d4a73", "#22669c", "#2a86bf", "#3fa9d6", "#6fc8e4", "#a5e0ef", "#d8f3f8", "#ffffff", "#ffe0b3", "#ffb35c", "#ff7a1a"]
PIOGGIA = ["#1c5560", "#1f7a6d", "#2f9e62", "#6fbf4b", "#c3d93f", "#ffe14a", "#ffb52e", "#ff7f27", "#ee4136", "#c42476", "#8d3bc4"]
RAFFICHE = ["#2b2a66", "#45329a", "#6a35ad", "#9438b0", "#bd3fa0", "#dd5286", "#f06f66", "#f99246", "#fdb92f", "#f9e06a", "#fffbe0"]
CARTE = {"neve": dict(titolo="Neve fresca", unita="cm", col=FREDDI, tot=[1, 2, 5, 10, 15, 20, 30, 40, 60, 80, 100], fascia=[.5, 1, 2, 3, 5, 7, 10, 15, 20, 30, 40], soglia=10),
         "pioggia": dict(titolo="Precipitazioni", unita="mm", col=PIOGGIA, tot=[1, 2, 5, 10, 20, 30, 40, 60, 80, 100, 150], fascia=[.5, 1, 2, 5, 10, 15, 20, 30, 40, 60, 80], soglia=20),
         "vento": dict(titolo="Raffiche di vento", unita="km/h", col=RAFFICHE, tot=[20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 140], fascia=[20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 140], soglia=60)}
PROB = dict(unita="%", col=FREDDI[:7]+FREDDI[8:10], liv=[10, 20, 30, 40, 50, 60, 70, 80, 90])
# nome, lat, lon, lato etichetta, spostamento verticale
ROMAGNA = [("Bellaria", 44.142, 12.471, 1), ("Rimini", 44.06, 12.566, 1), ("Riccione", 43.999, 12.656, 1, 5), ("Santarcangelo", 44.063, 12.447, -1), ("Villa Verucchio", 44.004, 12.433, -1),
 ("San Marino", 43.936, 12.447, 1), ("San Leo", 43.896, 12.344, 1), ("Novafeltria", 43.894, 12.289, -1, -10), ("Pennabilli", 43.818, 12.266, 1),
 ("Carpegna", 43.781, 12.339, 1), ("Casteldelci", 43.791, 12.155, 1, -24), ("M. Fumaiolo", 43.787, 12.071, -1, -6), ("Bagno di R.", 43.837, 11.961, -1),
 ("Campigna", 43.873, 11.745, -1), ("Urbino", 43.726, 12.636, 1), ("Cesena", 44.139, 12.243, 1), ("Forlì", 44.222, 12.041, 1),
 ("Faenza", 44.286, 11.883, 1), ("Ravenna", 44.416, 12.20, 1), ("Sarsina", 43.919, 12.143, -1, 6), ("Modigliana", 44.158, 11.793, -1), ("Cattolica", 43.963, 12.738, 1, -4)]
REGIONE = [("Piacenza", 45.052, 9.693, 1), ("Parma", 44.801, 10.328, 1), ("Reggio Emilia", 44.698, 10.631, 1), ("Modena", 44.647, 10.925, 1), ("Bologna", 44.494, 11.343, 1),
 ("Ferrara", 44.838, 11.62, 1), ("Ravenna", 44.416, 12.20, 1), ("Forlì", 44.222, 12.041, 1), ("Rimini", 44.06, 12.566, 1),
 ("Bobbio", 44.771, 9.386, 1), ("Berceto", 44.51, 9.99, -1), ("Castelnovo M.", 44.434, 10.402, -1), ("Sestola", 44.231, 10.772, -1), ("Porretta T.", 44.159, 10.972, 1, -8),
 ("Loiano", 44.268, 11.322, 1), ("Campigna", 43.873, 11.745, -1), ("M. Fumaiolo", 43.787, 12.071, -1, -8), ("Pennabilli", 43.818, 12.266, 1), ("Cesena", 44.139, 12.243, 1)]
# riquadro, altezza della mappa in pixel (proporzioni vere), luoghi, tabella a due colonne
ZONE = {"regione": dict(nome="Emilia-Romagna", box=(9.05, 13.06, 43.65, 45.20), alt=582, luoghi=REGIONE, bordo=True,
          tab=(("Appennino", ["Bobbio", "Berceto", "Castelnovo M.", "Sestola", "Porretta T.", "Loiano", "Campigna", "M. Fumaiolo", "Pennabilli"]),
               ("Pianura e costa", ["Piacenza", "Parma", "Reggio Emilia", "Modena", "Bologna", "Ferrara", "Ravenna", "Forlì", "Rimini"]))),
        "romagna": dict(nome="Romagna", box=(11.35, 13.12, 43.55, 44.50), alt=800, luoghi=ROMAGNA, bordo=False,
          tab=(("", ["Bellaria", "Rimini", "Villa Verucchio", "San Marino", "Novafeltria"]), ("", ["San Leo", "Pennabilli", "Carpegna", "M. Fumaiolo", "Campigna"])))}
# quote note: a ogni corsa si confrontano con il rilievo scaricato, per accorgersi di mappe o punti spostati
QUOTE = {"Bobbio": 272, "Berceto": 808, "Castelnovo M.": 700, "Sestola": 1020, "Porretta T.": 349, "Loiano": 714, "Campigna": 1068, "M. Fumaiolo": 1407, "Pennabilli": 629, "San Marino": 650, "San Leo": 589,
         "Novafeltria": 275, "Carpegna": 748, "Casteldelci": 612, "Bagno di R.": 491, "Urbino": 485, "Sarsina": 243, "Modigliana": 185}
def verifica_geografia():
    h = rilievo(); male = []
    for n, a, o in sorted({l[:3] for l in REGIONE+ROMAGNA}):
        v = valore(h, a, o); att = QUOTE.get(n); ok = v < 130 if att is None else abs(v-att) < 200
        if not ok: male.append(f"{n}: rilievo {v:.0f} m, atteso {att if att else 'pianura'}")
    print("  geografia:", "tutte le quote tornano" if not male else "DA CONTROLLARE -> "+"; ".join(male), flush=True); return male
GG = ["lun", "mar", "mer", "gio", "ven", "sab", "dom"]; ROMA = ZoneInfo("Europe/Rome")
num = lambda v: f"{v:.1f}".replace(".", ",").replace(",0", "")
uno = lambda v: "0" if v < .05 else f"{v:.1f}".replace(".", ",") if v < 9.95 else f"{v:.0f}"

def periodo(ini, a, b, demo):
    if demo: return f"Esempio, da +{a} a +{b} ore"
    x, y = ((ini+timedelta(hours=k)).astimezone(ROMA) for k in (a, b)); g = lambda t: f"{GG[t.weekday()]} {t:%d/%m}"
    return f"{g(x)}, ore {x:%H}-{y:%H}" if x.date() == y.date() else f"da {g(x)} ore {x:%H} a {g(y)} ore {y:%H}"

def valore(c, la, lo):
    """Media dei punti entro circa 1 km: il valore del paese, non del singolo pixel."""
    i, j = int((la-LAT0)/(LAT1-LAT0)*(NY-1)), int((lo-LON0)/(LON1-LON0)*(NX-1)); s = np.s_[i-4:i+6, j-4:j+6]
    return float(np.nanmean(c[s][np.hypot((GLAT[s]-la)*111, (GLON[s]-lo)*80) < 1]))

FONDO = {}
def prepara(z):
    """Parti fisse di ogni inquadratura, al pixel della carta: rilievo ombreggiato, mare, confini."""
    Z = ZONE[z]; X0, X1, Y0, Y1 = Z["box"]; W, H = 1080, Z["alt"]
    lon, lat = np.meshgrid(X0+(np.arange(W)+.5)/W*(X1-X0), Y0+(np.arange(H)+.5)/H*(Y1-Y0))
    bordi = json.load(open(os.path.join(QUI, "dati", "confini.json"))); pt = np.c_[lon.ravel(), lat.ravel()]
    def dentro(pp):
        m = np.zeros(lon.shape, bool)
        for p in pp: m |= Path(p).contains_points(pt).reshape(lon.shape)
        return m
    terra, reg, rom = dentro(bordi["terra"]), dentro(bordi["regione"]), dentro(bordi["romagna"]); h = rilievo(lon, lat, 10, z)
    passo = (Y1-Y0)*111200/H; omb = LightSource(315, 42).hillshade(h, vert_exag=2.2 if z == "romagna" else 3.2, dx=passo, dy=passo)[..., None]
    base = np.array([.115, .185, .235])*(.45+1.1*omb); base[~terra] = (.035, .10, .155)
    FONDO[z] = dict(terra=terra, reg=reg, rom=rom, omb=omb, base=base, bordi=bordi, ij=[(lat-LAT0)/(LAT1-LAT0)*(NY-1), (lon-LON0)/(LON1-LON0)*(NX-1)])

def quote_neve(z, f):
    """Quota neve mediana di ogni fascia di 3 ore in Emilia e in Romagna; None dove non piove abbastanza."""
    B = FONDO[z]; M = dict(Emilia=B["reg"] & ~B["rom"], Romagna=B["reg"] & B["rom"]); out = {k: [] for k in M}
    for n, d in zip(f["qn"], f["qd"]):
        d, n = (map_coordinates(x, B["ij"], order=0, mode="nearest") for x in (d, n))
        for k, m in M.items():
            s = m & (d > .3); out[k].append(float(np.median(n[s]/d[s])) if s.sum() > .05*max(m.sum(), 1) else None)
    return out

def testo_quota(v):
    v = [max(round(x/50)*50, 0) for x in v if x is not None]
    if not v: return "asciutto"
    n = lambda x: f"{x:.0f} m" if x else "la pianura"; a, b = min(v), max(v)
    return f"circa {a:.0f} m" if a == b and a else "fino in pianura" if a == b else f"tra {n(a)} e {n(b)}"

def disegna(z, dato, liv, col, unita, titolo, sotto, colonne, quota, corse, file, demo, limite=None, nota="", vento=None):
    """colonne = [(intestazione, funzione(la, lo) -> testo, grande)]; limite = campo neve per la linea bianca."""
    Z = ZONE[z]; B = FONDO[z]; X0, X1, Y0, Y1 = Z["box"]; giu = 130+Z["alt"]; terra, omb = B["terra"], B["omb"]
    fig = plt.figure(figsize=(10.8, 13.5), dpi=100, facecolor=NAVY)
    t = lambda x, y, s, **k: fig.text(x/1080, 1-y/1350, s, **{"color": TESTO, "va": "baseline", **k})
    t(44, 66, titolo, size=29, weight="bold"); t(44, 103, f"{Z['nome']} · {sotto}", size=15.5, color=TENUE)
    t(1036, 64, "MeteoMarreno.it", size=17, weight="bold", color=ARANCIO, ha="right")
    d = map_coordinates(dato, B["ij"], order=1, mode="nearest"); cm = ListedColormap(col[:-1]); cm.set_over(col[-1])
    rgb = cm(BoundaryNorm(liv, len(liv)-1)(np.maximum(d, liv[0])))[..., :3]*np.clip(.58+.6*omb, 0, 1.06)
    ovunque = vento is not None                   # il vento si colora anche sul mare
    img = np.where(((terra | ovunque) & (d >= liv[0]))[..., None], rgb, B["base"])
    if Z["bordo"]: img = np.where(B["reg"][..., None] | ~terra[..., None], img, img*.5+.02)   # fuori regione attenuato
    ax = fig.add_axes([0, 1-giu/1350, 1, Z["alt"]/1350]); ax.imshow(np.clip(img, 0, 1), extent=[X0, X1, Y0, Y1], origin="lower", aspect="auto", interpolation="nearest")
    ax.set_xlim(X0, X1); ax.set_ylim(Y0, Y1); ax.axis("off")
    for l in B["bordi"]["linee"]: ax.plot(*np.array(l).T, color="#ffffff" if ovunque else "#dfeaf2", lw=1.3 if ovunque else .9, alpha=.85 if ovunque else .5)
    if Z["bordo"]:
        for l in B["bordi"]["regione"]: ax.plot(*np.array(l).T, color="white", lw=1.8)
    if limite is not None:
        q = np.ma.masked_where(~terra, gaussian_filter(map_coordinates(limite, B["ij"], order=1, mode="nearest"), 9 if Z["bordo"] else 5))   # linea pulita, senza frastagli
        if q.max() > 1 > q.min(): ax.contour(np.linspace(X0, X1, 1080), np.linspace(Y0, Y1, Z["alt"]), q, [1], colors="white", linewidths=1.9, linestyles="dashed")
    if vento is not None and vento[0] is not None:
        gx, gy = np.meshgrid(np.arange(36, 1080, 54), np.arange(30, Z["alt"], 54)); k = [(Y0+gy/Z["alt"]*(Y1-Y0)-LAT0)/(LAT1-LAT0)*(NY-1)/2, (X0+gx/1080*(X1-X0)-LON0)/(LON1-LON0)*(NX-1)/2]
        u, v = (map_coordinates(x, k, order=1, mode="nearest") for x in vento); m = np.maximum(np.hypot(u, v), 1e-6); w = m > 4
        ax.quiver((X0+gx/1080*(X1-X0))[w], (Y0+gy/Z["alt"]*(Y1-Y0))[w], (u/m)[w], (v/m)[w], pivot="mid", units="dots", scale_units="dots", scale=1/25, width=2.3, headwidth=4.2, headlength=4.6, headaxislength=4, color="white", alpha=.82, zorder=3)
    for n, la, lo, s, *dy in Z["luoghi"]:
        v = valore(dato, la, lo); vt = f"{v:.0f}%" if unita == "%" else f"<{num(liv[0])}" if 0.05 <= v < liv[0] else uno(v) if liv[0] < 1 else f"{v:.0f}"
        ax.plot(lo, la, "o", ms=4.5, mfc="white", mec=NAVY, mew=1)
        ax.annotate(f"{n}  {vt}", (lo, la), xytext=(8*s, dy[0] if dy else 0), textcoords="offset points", ha="left" if s > 0 else "right", va="center", size=11.5,
                    color="white", weight="semibold", bbox=dict(boxstyle="round,pad=.28", fc=NAVY, ec="none", alpha=.84), zorder=5)
    if demo: ax.text(*((.015, .035) if Z["bordo"] else (.985, .035)), "DATI INVENTATI: PROVA GRAFICA", transform=ax.transAxes, ha="left" if Z["bordo"] else "right", size=17, weight="bold",
                     color=NAVY, bbox=dict(fc=ARANCIO, ec="none", pad=8), zorder=9)
    la = fig.add_axes([44/1080, 1-(giu+42)/1350, 992/1080, 18/1350]); la.axis("off"); n = len(col); la.set_xlim(0, n); la.set_ylim(0, 1)
    for i, c in enumerate(col):
        la.add_patch(plt.Rectangle((i, 0), .97, 1, fc=c))
        t(44+992*i/n, giu+63, num(liv[i])+(f" {unita}" if i == 0 else "")+("+" if i == n-1 and unita != "%" else ""), size=11.5, color=TENUE)
    su = giu+90; fig.add_artist(FancyBboxPatch((44/1080, 1-1272/1350), 992/1080, (1272-su)/1350, boxstyle="round,pad=0,rounding_size=.012", fc=CARTA, ec="none", mutation_aspect=.8))
    xs = (215, 313, 408) if len(colonne) == 3 else (250, 385)
    for cx, (gruppo, nomi) in enumerate(Z["tab"]):
        x = 66+cx*500; passo = (1272-su-72)/len(nomi); t(x, su+27, gruppo, size=13, weight="bold", color=ARANCIO)
        for dx, c in zip(xs, colonne): t(x+dx, su+27, c[0], size=11, color=TENUE, ha="center")
        for i, nome in enumerate(nomi):
            a, o = next(l[1:3] for l in Z["luoghi"] if l[0] == nome); y = su+63+i*passo; t(x, y, nome, size=14.5, weight="semibold")
            for dx, c in zip(xs, colonne): t(x+dx, y, c[1](a, o), ha="center", **(dict(size=19, weight="bold", color=ARANCIO) if c[2] else dict(size=14.5)))
    t(66, 1256, nota if vento is not None else "Quota neve: "+(f"Emilia {testo_quota(quota['Emilia'])}, " if Z["bordo"] else "")+f"Romagna {testo_quota(quota['Romagna'])}."+(f" {nota}" if nota else ""), size=12.5, color=TENUE)
    v = LAV["R"]["rete"]; t(44, 1297, "Raffiche e direzione a 10 metri dal suolo." if vento is not None else (f"Corretta con {v['stazioni']} stazioni ({v['fonte']}): errore sulla temperatura da {num(v['errore_prima'])} a {num(v['errore_dopo'])} gradi nella verifica di partenza." if v["usata"]
                                      else "Solo modelli: in questa corsa la correzione con le stazioni non è stata applicata."), size=10.5, color=TESTO)
    t(44, 1316, "Media di " + ", ".join(f"{k} ({v:%H}Z)" for k, v in corse.items()) + ". Elaborazione automatica, non è un'allerta ufficiale.", size=10.5, color=TENUE)
    t(44, 1335, "Dati: Agenzia ItaliaMeteo in cooperazione con Arpae SIMC, DWD, ECMWF (CC BY 4.0, rielaborati). Rilievo: Terrain Tiles (AWS).", size=10.5, color=TENUE)
    fig.canvas.draw(); im = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]); plt.close(fig)
    # 256 colori per file leggeri: quelli della legenda, del testo e del fondo sono garantiti, gli altri si adattano
    rgb = lambda c: tuple(int(c[i:i+2], 16) for i in (1, 3, 5)); fissi = [rgb(c) for c in dict.fromkeys(list(col)+[NAVY, CARTA, ARANCIO, TESTO, TENUE])]
    pal = im.quantize(256-len(fissi)).getpalette()[:3*(256-len(fissi))]; p = Image.new("P", (1, 1)); p.putpalette([x for c in fissi for x in c]+pal)
    im.save(file[:-4]+".webp", quality=82, method=4)      # versione leggera per il sito; il PNG resta per i social
    im.quantize(palette=p, dither=Image.Dither.NONE).save(file, optimize=True)

LAV = {}
def _uno(j):
    R, ini, corse, demo, uscita = (LAV[k] for k in ("R", "ini", "corse", "demo", "uscita")); z, carta, tipo, a, b = j; C = CARTE[carta]; f = R["fasce"]; s = np.s_[a//3:b//3]
    quota = {k: v[s] for k, v in LAV["quote"][z].items()}; u = C["unita"]
    file = f"{carta}-{z}-{tipo}-{b:03d}.png"; limite = f["neve"][s].sum(0) if carta == "pioggia" and tipo != "prob" else None
    nota = "Linea tratteggiata: neve oltre 1 cm." if limite is not None else ""; per = periodo(ini, a, b, demo)
    vento = None
    if carta == "vento": vento = (f["u"][s].mean(0), f["v"][s].mean(0)) if tipo.endswith("h") else (None, None); nota = "Frecce: direzione media del vento." if tipo.endswith("h") else "Valori dei modelli, senza correzione con le stazioni."
    if tipo in ("tot", "prob"):
        T = R["totali"][b][carta]; so = C["soglia"]; col = [(f"{u} attesi", lambda y, x: (lambda v: "<1" if .05 <= v < .95 else f"{v:.0f}")(valore(T['media'], y, x)), 1), ("da – a", lambda y, x: f"{valore(T['basso'], y, x):.0f} – {valore(T['alto'], y, x):.0f}", 0),
                                                           (f"prob. {so} {u}", lambda y, x: f"{valore(T['prob'][so], y, x):.0f}%", 0)]
        if tipo == "tot": arg = (T["media"], C["tot"], C["col"], u, f"Raffiche massime in {b} ore" if carta == "vento" else f"{C['titolo']}: totale {b} ore")
        else: arg = (T["prob"][so], PROB["liv"], PROB["col"], "%", f"Probabilità di raffiche oltre {so} {u}" if carta == "vento" else f"Probabilità di almeno {so} {u} in {b} ore")
    else:
        D, K = (f[carta][x].max(0) if carta == "vento" else f[carta][x].sum(0) for x in (s, np.s_[:b//3]))
        col = [(f"{u} in {b-a} ore", lambda y, x: uno(valore(D, y, x)), 1), ("massima finora" if carta == "vento" else "dall'inizio", lambda y, x: uno(valore(K, y, x)), 0)]; arg = (D, C["fascia"], C["col"], u, f"Raffiche massime in {b-a} ore" if carta == "vento" else f"{C['titolo']} in {b-a} ore")
    disegna(z, *arg, per, col, quota, corse, f"{uscita}/{file}", demo, limite, nota, vento)
    return dict(zona=z, carta=carta, tipo=tipo, da=a, a=b, periodo=per, file=file)

def scrivi(R, corse, ini, ore, uscita, demo=False):
    shutil.rmtree(uscita, ignore_errors=True); os.makedirs(uscita)
    if "vento" not in R["fasce"]: CARTE.pop("vento", None)
    for z in ZONE: prepara(z)
    male = [] if demo else verifica_geografia()
    LAV.update(R=R, ini=ini, corse=corse, demo=demo, uscita=uscita, quote={z: quote_neve(z, R["fasce"]) for z in ZONE})
    fin = [("tot", 0, b) for b in R["totali"]]+[("prob", 0, b) for b in R["totali"]]+[(f"{p}h", a, a+p) for p in (3, 6, 9) for a in range(0, ore-p+1, p)]
    lav = [(z, c, *w) for z in ZONE for c in CARTE for w in fin]
    import multiprocessing as mp
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1), mp_context=mp.get_context("fork")) as ex: elenco = list(ex.map(_uno, lav))
    luoghi = []
    for n, a, o in sorted({l[:3] for l in REGIONE+ROMAGNA}):
        v = dict(nome=n, lat=a, lon=o, ogni3ore={c: [round(valore(x, a, o), 1) for x in R["fasce"][c]] for c in CARTE}, totali={})
        for b, T in R["totali"].items():
            v["totali"][b] = {c: dict(media=round(valore(T[c]["media"], a, o), 1), basso=round(valore(T[c]["basso"], a, o), 1), alto=round(valore(T[c]["alto"], a, o), 1), prob={s: round(valore(p, a, o)) for s, p in T[c]["prob"].items()},
                                      modelli={m: round(valore(x[c], a, o), 1) for m, x in T["per_modello"].items() if c in x}) for c in CARTE}
        luoghi.append(v)
    import datetime as dt
    ind = dict(generato=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), inizio=ini.isoformat(), ore=ore, dimostrativo=demo, rete=R["rete"], geografia_da_controllare=male, sezione=R["sezione"], corse={k: v.isoformat() for k, v in corse.items()}, carte=elenco)
    json.dump(dict(ind, luoghi=luoghi), open(f"{uscita}/valori.json", "w"), ensure_ascii=False); open(f"{uscita}/indice.js", "w").write("window.CARTE="+json.dumps({k: v for k, v in ind.items() if k != "sezione"}, ensure_ascii=False)+";")
    shutil.copy(os.path.join(QUI, "visore.html"), uscita); print(len(elenco), "carte scritte in", uscita)
