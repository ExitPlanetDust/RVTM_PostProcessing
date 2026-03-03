# RVTM Processor — Usage Guide

Normalizes an RVTM CSV into one row per (requirement, environment, scenario) and generates interactive Plotly charts for coverage analysis and scenario clustering.

---

## Prerequisites

Anaconda Python (3.10+) with standard packages. No additional installs needed.

Verify your Anaconda Python path:
```bash
which python   # or
/opt/anaconda3/bin/python --version
```

---

## Files

| File | Purpose |
|---|---|
| `rvtm_processor.py` | Main script |
| `rvtm_config.json` | Configuration — edit this for each RVTM |
| `RVTM.csv` | Input RVTM (CSV format) |
| `RVTM_Post_Processed.csv` | Output — normalized rows |
| `charts/` | Output — interactive HTML charts |

---

## Quick Start

```bash
cd /path/to/RVTM_Graoh
/opt/anaconda3/bin/python rvtm_processor.py --config rvtm_config.json
```

If `python` resolves to Anaconda already:
```bash
python rvtm_processor.py
```

The script prints progress and the location of each output file.

---

## Preparing Your Input File

The input must be a **CSV file**. If your RVTM is in Excel (.xlsx), export it first:

1. Open the file in Excel
2. **File → Save As → CSV UTF-8 (Comma delimited)**
3. Point `input_file` in the config to the saved `.csv`

Multi-line cell content (scenarios separated by newlines inside a single cell) is preserved correctly by standard CSV export.

---

## Configuration (`rvtm_config.json`)

```json
{
  "rvtm": {
    "input_file": "RVTM.csv",
    "header_row": 3,
    "data_start_row": 4,
    "columns": {
      "requirement_id": "Requirement",
      "req_text": "Text",
      "environment": "Environment",
      "scenario": "Scenario",
      "pass_status": "Pass"
    }
  }
}
```

- `header_row` — 1-based row number of the column header row
- `data_start_row` — 1-based row where data begins (typically `header_row + 1`)
- `columns` — exact column header names in your CSV

### Separators

Controls how multi-value cells are split. The **first separator that produces more than one token** is used — list them most-specific first.

```json
"separators": {
  "environment": [",", " "],
  "scenario": ["\n", ","]
}
```

Examples with these defaults:

| Cell value | Result |
|---|---|
| `"Lab2, Lab 3"` | `["Lab2", "Lab 3"]` (comma wins over space) |
| `"Lab7 Lab8"` | `["Lab7", "Lab8"]` (space, no comma present) |
| `"scen.a\nscen.b"` | `["scen.a", "scen.b"]` (newline) |

### Scenario-to-Environment Mapping (Optional)

Maps scenario names to environments using **case-insensitive substring matching**. The first matching pattern wins — put more specific patterns first.

```json
"scenario_env_mapping": {
  "thisisab": "AwesomeLab77",
  "asu": "Lab2",
  "m": "Lab3"
}
```

- `"thisisab"` matches anywhere in the scenario name → assigns `AwesomeLab77`
- `"asu"` matches `.asu` suffix scenarios → assigns `Lab2`
- `"m"` matches `.m` suffix scenarios → assigns `Lab3`

**Omit this key entirely** (or set it to `{}`) to leave multi-environment cells verbatim — one row per scenario, environment cell unchanged.

### Output

```json
"output": {
  "output_file": "RVTM_Post_Processed.csv",
  "not_mapped_value": "not_mapped",
  "charts_dir": "charts"
}
```

- `output_file` — path for the normalized output CSV
- `not_mapped_value` — sentinel written when no valid environment or scenario is found
- `charts_dir` — directory where HTML chart files are saved

### Clustering

```json
"clustering": {
  "n_clusters": 3,
  "random_state": 42
}
```

- `n_clusters` — number of K-Means clusters; increase for larger RVTMs
- `random_state` — reproducibility seed

The script automatically reduces `n_clusters` if there are fewer unique scenarios/requirements than requested.

---

## Complete Example Config

```json
{
  "rvtm": {
    "input_file": "RVTM.csv",
    "header_row": 3,
    "data_start_row": 4,
    "columns": {
      "requirement_id": "Requirement",
      "req_text": "Text",
      "environment": "Environment",
      "scenario": "Scenario",
      "pass_status": "Pass"
    }
  },
  "separators": {
    "environment": [",", " "],
    "scenario": ["\n", ","]
  },
  "scenario_env_mapping": {
    "asu": "Lab2",
    "m": "Lab3"
  },
  "output": {
    "output_file": "RVTM_Post_Processed.csv",
    "not_mapped_value": "not_mapped",
    "charts_dir": "charts"
  },
  "clustering": {
    "n_clusters": 3,
    "random_state": 42
  }
}
```

---

## Row Expansion Logic

Each source row is expanded based on what is present in the environment and scenario cells:

| Case | Environment cell | Scenario cell | Result |
|---|---|---|---|
| A | empty | empty | 1 row: both set to `not_mapped` |
| B | present | empty | 1 row per split environment, scenario = `not_mapped` |
| C | empty | present | 1 row per split scenario, environment = `not_mapped` |
| D | present | present | 1 row per split scenario, environment kept verbatim (no mapping) |
| E | present | present | 1 row per split scenario, environment resolved via `scenario_env_mapping` |

---

## Output Charts

All charts are saved as standalone HTML files in `charts_dir` and can be opened in any browser. Hover over any element for details.

| Chart | File | What it shows |
|---|---|---|
| Coverage heatmap | `coverage_heatmap.html` | Binary grid: which requirements are covered by which scenarios |
| Scenario reuse | `scenario_reuse_bar.html` | How many requirements each scenario covers (sorted descending) |
| Environment hierarchy | `env_scenario_sunburst.html` | Nested drill-down: environment → scenario → requirement count |
| Scenario clusters | `scenario_clusters.html` | K-Means groupings of scenarios by name similarity (PCA 2D) |
| Scenario similarity | `scenario_similarity.html` | Pairwise cosine similarity between all scenarios |
| Requirement clusters | `req_clusters.html` | K-Means groupings of requirements by text similarity (PCA 2D) |
| Requirement similarity | `req_similarity.html` | Pairwise cosine similarity between all requirement texts |

---

## Running Tests

```bash
/opt/anaconda3/bin/python -m pytest test_rvtm_processor.py -v
```

Expected: **85 passed**.

---

## Using a Different Config File

You can maintain multiple config files for different RVTMs and pass them explicitly:

```bash
python rvtm_processor.py --config medical_device_config.json
python rvtm_processor.py --config avionics_config.json
python rvtm_processor.py --config software_platform_config.json
```
