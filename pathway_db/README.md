# pathway_db

Place gene-set (GMT) files here; they are passed to training via `--gmt` and define the
gene → pathway masks that structure both pathway encoders.

Download from MSigDB (<https://www.gsea-msigdb.org/gsea/downloads.jsp>, free registration)
into `pathway_db/msigdb/`:

| File | Role |
|---|---|
| `c5.all.v2026.1.Hs.symbols.gmt` | **Default prior.** GO (BP/MF/CC) + HPO; 1,828 gene sets pass the ≥ 15-gene filter |
| `c2.cp.reactome.v2026.1.Hs.symbols.gmt` | Alternative prior (Reactome) |

Any symbol-based GMT works. KEGG collections use Entrez IDs in some releases and are subject to
KEGG's licence terms.
