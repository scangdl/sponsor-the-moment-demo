# Sponsor the Moment — free static demo

Static demo for the Kaggle **PetFinder.my AI Fur Good** competition.

- Live mirror: https://scangdl.github.io/sponsor-the-moment-demo/
- Primary demo: https://mascotas.scangdl.com
- Public notebook: https://www.kaggle.com/code/petynet/sponsor-the-moment-petfinder
- Video: https://youtu.be/3hOvKt1lfas

The real XGBoost regression model runs entirely in the visitor's browser:
its 400 trees ship as `modelo_v2_arboles.json` and are evaluated in pure
JavaScript. There is no application server, database, paid API, or CDN
runtime. GitHub Pages serves only static files, so hosting and inference
cost **US$0** for this demo; the marginal cost per additional user is
effectively zero.

Honest validation: GroupKFold by rescuer, MAE 0.901, with 83.0% of
predictions exact or within one AdoptionSpeed step. Adoption speed is a
declared proxy for donation conversion because the starter data contains
no donation outcomes. The donation flow in this demo is simulated and does
not collect money or payment details.

## Files

- `index.html` — page structure
- `styles.css` — responsive presentation, no external assets
- `app.js` — feature construction, pure-JavaScript tree inference, UI
- `modelo_v2_arboles.json` — exported XGBoost trees
- `modelo_v2_metadata.json` — feature order and frequency maps
- `.nojekyll` — tells GitHub Pages to serve the files as-is

## Run locally

```bash
python3 -m http.server 8000
# open http://localhost:8000
```
