# pathway_db

GMT gene-set files used as the biological prior (`--gmt`).

## Included (MSigDB, CC BY 4.0)

| File | Role |
|---|---|
| `msigdb/c5.all.v2026.1.Hs.symbols.gmt` | **Main model.** GO (BP/MF/CC) + HPO, 16,283 gene sets → 1,828 kept after the ≥15-gene filter |
| `msigdb/c2.cp.reactome.v2026.1.Hs.symbols.gmt` | Pathway-database comparison arm (Reactome) |
| `reference/hgnc_protein_coding_gene.txt` | HGNC protein-coding gene list (gene universe for coverage analyses) |

MSigDB: Liberzon A. *et al.*, *Cell Systems* 2015; Subramanian A. *et al.*, *PNAS* 2005.

## Not included — download yourself

The other collections swept by the coverage-analysis scripts are omitted to keep the repo small.
**KEGG-derived files are omitted because KEGG's licence does not permit redistribution.**

Download from <https://www.gsea-msigdb.org/gsea/downloads.jsp> (free registration) and place them in
`pathway_db/msigdb/`:

- `h.all`, `c1.all`, `c2.cgp`, `c2.cp`, `c2.cp.wikipathways`, `c3.all`, `c4.all`, `c6.all`, `c7.all`, `c8.all` (symbols)
- `c2.cp.kegg_legacy` / `c2.cp.kegg_medicus` — subject to KEGG terms of use
  (note: `kegg_legacy` is distributed with **Entrez IDs**; convert to symbols before use)
