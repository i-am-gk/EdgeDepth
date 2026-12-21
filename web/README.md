# EdgeDepth — web showcase

Next.js (App Router) + TypeScript + Tailwind CSS. Vercel root directory: `web/`.

```bash
npm install
npm run sync-results   # copies ../results/*.json -> data/, ../results/assets/* -> public/assets/
npm run build
npm start
```

Data contract: see `data/SCHEMA.md`. All displayed numbers come from `data/*.json`;
pending runs render explicit pending states — no fabricated values.
Live in-browser inference uses `onnx-community/depth-anything-v2-small`
(verified via the Hugging Face API, Apache-2.0) behind an explicit button
via a pinned CDN ESM dynamic import on explicit click only, so no weights
or runtime download on page load and the bundle stays lean.
