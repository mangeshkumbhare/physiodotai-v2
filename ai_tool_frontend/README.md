# PhysioDotAI frontend

This React/Vite frontend is deployed to GitHub Pages as a separate site from
the clinic homepage.

## GitHub Pages

The Pages workflow builds the repository root and deploys `dist/`. Configure
the repository's Pages source to **GitHub Actions**. The build writes the
`VITE_API_BASE_URL` variable into the client bundle; set it to the public API
base URL, including `/api/v1`. The default is
`https://api.physiodotai.thephysiohub.in/api/v1`.

`public/CNAME` contains `physiodotai.thephysiohub.in`. Add a DNS CNAME record
for `physiodotai` pointing to `mangeshkumbhare.github.io`, then enable HTTPS in
the repository's Pages settings after DNS validation.

The frontend contains no LLM credentials or knowledge-base files. Keep provider
credentials and the FAISS index on the backend host.

## Local development

```bash
npm ci
npm run dev
```

Without `VITE_API_BASE_URL`, Vite uses `/api/v1` and proxies API requests to the
local backend at `http://127.0.0.1:8001`.
