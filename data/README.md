# Data Sources & Manual Download Instructions

## Primary Research Dataset (University of Strathclyde, 2021)

- **Title:** Data for: "DC Fault Management Strategy for Continuous Operation of HVDC Grids based on Customized Hybrid MMC"
- **Publisher:** University of Strathclyde (2021)
- **DOI:** https://doi.org/10.15129/856d4919-396e-4dcc-9841-f5ffb778b164
- **Catalogue URL:** https://pureportal.strath.ac.uk/en/datasets/data-for-dc-fault-management-strategy-for-continuous-operation-of/
- **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0) — https://creativecommons.org/licenses/by/4.0/legalcode
- **Data type:** Published academic EMT simulation/research figure series — **not** operational utility HVDC records, TFR/BGS files, or proprietary company data.

## Expected Files (from DataCite metadata, ~2.2 MB total)

Catalogue lists six `.xlsx` files (reported sizes: `10 KB`, `112 KB`, `236 KB`, `290 KB`, `666 KB`, `894 KB`):

1. `Figure_4.xlsx`
2. `Figure_7.xlsx`
3. `Figure_8.xlsx`
4. `Figure_9.xlsx`
5. `Figure_11.xlsx`
6. `Figure_12.xlsx`

## Manual Download Steps

Automated HTTP retrieval from `pureportal.strath.ac.uk` returned `HTTP 403 Forbidden` (`cf-mitigated: challenge`, Cloudflare browser challenge). To supply the raw files locally:

1. Open https://doi.org/10.15129/856d4919-396e-4dcc-9841-f5ffb778b164 in a normal web browser.
2. Download the six CC BY 4.0 `.xlsx` files listed above.
3. Place them directly into `data/raw/` (this folder is gitignored except `.gitkeep`).
4. Do not rename, edit, or re-save the workbooks in Excel before hashing and profiling.

After placing the files in `data/raw/`, GridEvidence preflight will compute SHA-256 hashes, profile all sheets/columns/units/timestamps, and populate verified mappings in `data/source_manifest.json`.
