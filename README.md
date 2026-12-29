# Sponsor the Moment — free static demo (v3 ensemble)

Static demo for the Kaggle **PetFinder.my AI Fur Good** competition.

- Live mirror: https://scangdl.github.io/sponsor-the-moment-demo/
- Primary demo: https://mascotas.scangdl.com
- Public notebook: https://www.kaggle.com/code/petynet/sponsor-the-moment-petfinder
- Video: https://youtu.be/3hOvKt1lfas

The real ensemble model (XGBoost + HistGradientBoosting, mean of both)
runs entirely in the visitor's browser: both tree sets ship as
`modelo_v3_arboles.json` and are evaluated in pure JavaScript. There is
no application server, database, paid API, or CDN runtime. GitHub Pages
serves only static files, so hosting and inference cost **US$0** for
this demo; the marginal cost per additional user is effectively zero.

Honest validation: repeated GroupKFold by rescuer (3 group shuffles),
MAE 0.898 ± 0.002, vs 0.901 for the single XGBoost model it replaces.
Target encoding and TF-IDF/SVD text features were tested under the same
protocol and rejected: target encoding was inside the noise
(0.9002 ± 0.0013) and TF-IDF made it worse (0.9079 ± 0.0022).
Adoption speed is a declared proxy for donation conversion because the
starter data contains no donation outcomes. The donation flow in this
demo is simulated and does not collect money or payment details.

> **Before publishing:** `modelo_v3_arboles.json` and
> `modelo_v3_metadata.json` in this package are a clearly flagged
> synthetic placeholder (`"sintetico": true`; the page labels the score
> source as such). Replace both files with the ones exported from
> Kaggle by `exportar-ensemble.ipynb`, which trains the final ensemble
> on all the data and verifies Python/JS parity before writing them.

## Files

- `index.html` — page structure
- `styles.css` — responsive presentation, no external assets
- `app.js` — feature construction, pure-JavaScript ensemble inference, UI
- `modelo_v3_arboles.json` — exported XGBoost + HistGB trees
- `modelo_v3_metadata.json` — feature order and frequency maps
- `.nojekyll` — tells GitHub Pages to serve the files as-is (mirror only)

## Run locally

```bash
python3 -m http.server 8000
# open http://localhost:8000
```

Version 20261228-1 (English + ensemble, single upload).
