# Carte MeteoMarreno: neve e precipitazioni (prototipo)

Scarica ICON-2I, ICON-D2, ICON-EU ed ECMWF, li porta sul rilievo vero, li corregge con la rete MeteoMarreno e produce:
- **totali** dall'inizio a 24, 48 e 72 ore, con minimo-massimo e probabilita'
- **fasce** da 3, 6 e 9 ore
- tutto per **neve** (cm) e **precipitazioni** (mm, pioggia + neve fusa), su **regione** e **Romagna**
- `visore.html`: apre tutte le carte con i pulsanti
- `valori.json`: i numeri di ogni localita', modello per modello

## Avvio su GitHub
1. Crea un repository e carica tutti i file, compresa la cartella `.github`.
2. Apri **Actions > Carte meteo > Run workflow**. Ore: multiplo di 3, fino a 72.
3. Scarica `carte-meteo` in fondo alla pagina, estrailo e apri `visore.html`.

Parte anche da solo ogni 3 ore.

## Correzione con la rete
Legge `stations-proxy.php`. Scarta stazioni vecchie (oltre 90 minuti), con quota sbagliata o in disaccordo con le vicine.
Interpola lo scarto misura-modello per distanza e quota, e lo applica solo se l'errore cala nella verifica: ogni stazione viene prevista senza usarla.
La correzione svanisce in circa 5 ore; fino a 16 dove riconosce un cuscino freddo con vento debole.
Se la rete non risponde le carte escono lo stesso e lo scrivono in basso.

## Limiti
- Pesi, errori tipici e durate sono scelte iniziali, da tarare confrontando le previsioni con le misure.
- La correzione parte dalle misure di adesso: su un evento fra 2 giorni conta poco.
- Le stazioni correggono temperatura e umidita', non la pioggia.
- E' neve caduta, non neve al suolo. ICON-D2 arriva a 48 ore e ICON-2I a 72 dalla loro partenza: oltre restano gli altri modelli.

## Aggiungere una carta (es. temporali)
Una voce in `CARTE` (disegno.py) per titolo, unita' e colori, e il campo corrispondente in `fondi` (carte.py).

Prova senza rete: `python prova.py` (dati inventati).
