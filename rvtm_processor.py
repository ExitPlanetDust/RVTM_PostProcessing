# rvtm_processor.py
# Processes an RVTM (Requirements Verification Traceability Matrix) xlsx/csv file,
# normalizes it to one row per (requirement, environment, scenario), and generates
# interactive Plotly charts for coverage analysis and scenario clustering.
#
# Usage: python rvtm_processor.py --config rvtm_config.json

# === SECTION 1: IMPORTS ===

import re
import argparse
from pathlib import Path

import json

import numpy as np
import pandas as pd

import plotly.graph_objects as go
import plotly.express as px

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity


# === SECTION 2: CONFIG LOADING ===

REQUIRED_KEYS = [
    ("rvtm", "input_file"),
    ("rvtm", "header_row"),
    ("rvtm", "data_start_row"),
    ("rvtm", "columns"),
    ("separators", "environment"),
    ("separators", "scenario"),
    ("output", "output_file"),
]

def load_config(config_path: str) -> dict:
    """Load and validate a JSON config file. Raises ValueError for missing required keys."""
    with open(config_path, "r") as f:
        cfg = json.load(f)
    for top, sub in REQUIRED_KEYS:
        if top not in cfg or sub not in cfg[top]:
            raise ValueError(f"Config missing required key: {top}.{sub}")
    cfg.setdefault("output", {})
    cfg["output"].setdefault("output_file", "RVTM_Post_Processed.csv")
    cfg["output"].setdefault("not_mapped_value", "not_mapped")
    cfg["output"].setdefault("charts_dir", "charts")
    cfg.setdefault("clustering", {})
    cfg["clustering"].setdefault("n_clusters", 3)
    cfg["clustering"].setdefault("random_state", 42)
    cfg.setdefault("scenario_env_mapping", None)
    return cfg


# === SECTION 3: FILE INGESTION ===

def read_rvtm(config: dict) -> pd.DataFrame:
    """
    Read the input RVTM CSV file.
    Returns a DataFrame with canonical internal column names:
      req_id, req_text, environment, scenario, pass_status
    """
    input_file = config["rvtm"]["input_file"]
    header_row = config["rvtm"]["header_row"]  # 1-based
    col_map = config["rvtm"]["columns"]

    # pandas header= is 0-based; rows before header are skipped via skiprows
    # skiprows: skip rows 0..(header_row-2) i.e. the rows before the header
    skip = list(range(header_row - 1))
    df = pd.read_csv(input_file, header=0, skiprows=skip)

    # Rename configured column names to canonical internal names
    rename = {
        col_map["requirement_id"]: "req_id",
        col_map["req_text"]: "req_text",
        col_map["environment"]: "environment",
        col_map["scenario"]: "scenario",
        col_map["pass_status"]: "pass_status",
    }
    df = df.rename(columns=rename)

    # Keep only the canonical columns; drop any extras
    df = df[["req_id", "req_text", "environment", "scenario", "pass_status"]]

    # Drop fully blank rows
    df = df.dropna(how="all").reset_index(drop=True)

    # Convert all values to strings or None
    for col in df.columns:
        df[col] = df[col].where(df[col].notna(), None)
        df[col] = df[col].apply(lambda v: str(v).strip() if v is not None else None)
        df[col] = df[col].apply(lambda v: None if v == "" or v == "nan" else v)

    return df


# === SECTION 4: NORMALIZATION ===

def normalize_str(s: str) -> str:
    """Collapse whitespace and lowercase for comparison only. E.g. 'Lab 3' -> 'lab3'."""
    return re.sub(r"\s+", "", s).lower()


def split_with_priority(raw, separators: list) -> list:
    """
    Try each separator in priority order. Use the first that yields >1 token.
    '\\n' in config is treated as literal newline.
    Returns list of stripped, non-empty strings. Returns [] if raw is None/empty.
    """
    if not raw:
        return []
    for sep in separators:
        actual_sep = sep.replace("\\n", "\n")
        parts = [p.strip() for p in raw.split(actual_sep) if p.strip()]
        if len(parts) > 1:
            return parts
    # No separator split further; return as single-element list
    return [raw.strip()] if raw.strip() else []


def resolve_env_for_scenario(
    scenario: str,
    scenario_env_mapping: dict,
    split_envs: list,
    raw_env: str,
) -> str:
    """
    Match scenario against scenario_env_mapping using case-insensitive substring check.
    First matching pattern wins. Matched candidate env is then looked up in split_envs
    via normalize_str comparison. Falls back to raw_env if no match found.
    """
    if not scenario_env_mapping:
        return raw_env

    scenario_lower = scenario.lower()
    for pattern, candidate_env in scenario_env_mapping.items():
        if str(pattern).lower() in scenario_lower:
            # Check if candidate_env matches any of the split envs (normalized comparison)
            candidate_norm = normalize_str(str(candidate_env))
            for env_token in split_envs:
                if normalize_str(env_token) == candidate_norm:
                    return env_token  # return original-form env token
            # Candidate env not found among split envs — fall through to next pattern
    return raw_env  # fallback: keep raw env verbatim


def expand_row(
    row: dict,
    env_seps: list,
    scenario_seps: list,
    scenario_env_mapping: dict,
    not_mapped: str,
) -> list:
    """
    Expand a single source row into one or more normalized rows.
    Cases:
      A: env empty, scenario empty -> 1 row (not_mapped, not_mapped)
      B: env some, scenario empty  -> 1 row per split_env (env_i, not_mapped)
      C: env empty, scenario some  -> 1 row per split_scenario (not_mapped, scenario_j)
      D: both present, no mapping  -> 1 row per split_scenario (raw_env verbatim)
      E: both present, mapping     -> 1 row per split_scenario (env resolved via mapping)
    Returns list of dicts with keys: req_id, req_text, environment, scenario, pass_status, coverage_status
    """
    req_id = row["req_id"]
    req_text = row["req_text"]
    raw_env = row["environment"]
    raw_scenario = row["scenario"]
    pass_status = row["pass_status"]

    split_envs = split_with_priority(raw_env, env_seps)
    split_scenarios = split_with_priority(raw_scenario, scenario_seps)

    def make_row(env, scenario):
        return {
            "req_id": req_id,
            "req_text": req_text,
            "environment": env,
            "scenario": scenario,
            "pass_status": pass_status,
            "coverage_status": None,  # extensibility hook for future partial/full coverage logic
        }

    # Case A: both empty
    if not split_envs and not split_scenarios:
        return [make_row(not_mapped, not_mapped)]

    # Case B: env present, scenario empty
    if split_envs and not split_scenarios:
        return [make_row(e, not_mapped) for e in split_envs]

    # Case C: env empty, scenario present
    if not split_envs and split_scenarios:
        return [make_row(not_mapped, s) for s in split_scenarios]

    # Cases D and E: both present
    rows = []
    for scen in split_scenarios:
        if scenario_env_mapping:
            # Case E: resolve env via substring mapping
            env = resolve_env_for_scenario(scen, scenario_env_mapping, split_envs, raw_env)
        else:
            # Case D: keep raw_env verbatim
            env = raw_env
        rows.append(make_row(env, scen))
    return rows


def normalize_rvtm(df_raw: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Apply expand_row to every source row. Returns normalized DataFrame."""
    env_seps = config["separators"]["environment"]
    scenario_seps = config["separators"]["scenario"]
    mapping = config.get("scenario_env_mapping") or {}
    not_mapped = config["output"]["not_mapped_value"]

    expanded = []
    for _, row in df_raw.iterrows():
        expanded.extend(expand_row(row.to_dict(), env_seps, scenario_seps, mapping, not_mapped))

    df = pd.DataFrame(expanded)
    # Drop coverage_status column if all None (keeps output clean until logic is added)
    if df["coverage_status"].isna().all():
        df = df.drop(columns=["coverage_status"])
    return df.reset_index(drop=True)


# === SECTION 5: FILE OUTPUT ===

def write_normalized(df: pd.DataFrame, output_path: str) -> None:
    """Write normalized DataFrame to CSV."""
    df.to_csv(output_path, index=False)
    print(f"  Normalized file written: {output_path}")


# === SECTION 6: DATA PREPARATION FOR CHARTS ===

def build_coverage_matrix(df: pd.DataFrame, not_mapped: str) -> pd.DataFrame:
    """
    Binary req_id x scenario coverage matrix.
    Filters out not_mapped rows. Pivot value = 1 if combination exists.
    """
    filtered = df[(df["scenario"] != not_mapped) & (df["environment"] != not_mapped)].copy()
    if filtered.empty:
        return pd.DataFrame()
    filtered["covered"] = 1
    matrix = filtered.pivot_table(
        index="req_id", columns="scenario", values="covered", aggfunc="max", fill_value=0
    )
    return matrix


def build_scenario_reuse_df(df: pd.DataFrame, not_mapped: str) -> pd.DataFrame:
    """
    Per-scenario: count of unique req_ids and comma-joined req_id list.
    Sorted descending by req_count.
    """
    filtered = df[df["scenario"] != not_mapped]
    agg = (
        filtered.groupby("scenario")["req_id"]
        .agg(req_count="nunique", req_ids=lambda x: ", ".join(sorted(x.unique())))
        .reset_index()
        .sort_values("req_count", ascending=False)
    )
    return agg


def build_env_scenario_df(df: pd.DataFrame, not_mapped: str) -> pd.DataFrame:
    """Per-(environment, scenario): count of unique req_ids."""
    filtered = df[(df["scenario"] != not_mapped) & (df["environment"] != not_mapped)]
    agg = (
        filtered.groupby(["environment", "scenario"])["req_id"]
        .nunique()
        .reset_index(name="req_count")
    )
    return agg


# === SECTION 7: CLUSTERING ===

def compute_scenario_vectors(scenarios: list) -> tuple:
    """
    Character-level TF-IDF (ngram_range=(2,4)) for short opaque scenario codes.
    Returns (dense_matrix, fitted_vectorizer).
    """
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
    X = vec.fit_transform(scenarios).toarray()
    return X, vec


def compute_req_vectors(req_texts: list) -> tuple:
    """Word-level TF-IDF for natural language requirement text."""
    vec = TfidfVectorizer(stop_words="english")
    X = vec.fit_transform(req_texts).toarray()
    return X, vec


def cluster_kmeans(X: np.ndarray, n_clusters: int, random_state: int) -> np.ndarray:
    """Fit KMeans and return integer cluster label array."""
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init="auto")
    return km.fit_predict(X)


def project_pca_2d(X: np.ndarray) -> np.ndarray:
    """Project X to 2D using PCA. Returns (n_samples, 2) coordinate array."""
    if X.shape[0] < 2:
        return np.zeros((X.shape[0], 2))
    n_components = min(2, X.shape[0], X.shape[1])
    pca = PCA(n_components=n_components)
    coords = pca.fit_transform(X)
    if coords.shape[1] < 2:
        coords = np.hstack([coords, np.zeros((coords.shape[0], 1))])
    return coords


def compute_cosine_similarity_matrix(X: np.ndarray) -> np.ndarray:
    """Compute pairwise cosine similarity. Returns square matrix."""
    return cosine_similarity(X)


# === SECTION 8: CHART BUILDERS ===

def chart_coverage_heatmap(coverage_matrix: pd.DataFrame) -> go.Figure:
    """Binary req x scenario coverage heatmap."""
    fig = go.Figure(
        go.Heatmap(
            z=coverage_matrix.values,
            x=coverage_matrix.columns.tolist(),
            y=coverage_matrix.index.tolist(),
            colorscale="Blues",
            showscale=False,
            hovertemplate="Requirement: %{y}<br>Scenario: %{x}<br>Covered: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Requirement × Scenario Coverage Matrix",
        xaxis_title="Scenario",
        yaxis_title="Requirement ID",
        xaxis_tickangle=-45,
        height=max(300, len(coverage_matrix) * 40 + 100),
    )
    return fig


def chart_scenario_reuse_bar(reuse_df: pd.DataFrame) -> go.Figure:
    """Bar chart of scenarios by number of requirements they cover."""
    fig = px.bar(
        reuse_df,
        x="scenario",
        y="req_count",
        hover_data={"req_ids": True, "req_count": True},
        labels={"req_count": "Requirements Covered", "scenario": "Scenario"},
        title="Scenario Reuse: Requirements Covered per Scenario",
        color="req_count",
        color_continuous_scale="Blues",
    )
    fig.update_layout(xaxis_tickangle=-45, coloraxis_showscale=False)
    return fig


def chart_env_scenario_sunburst(env_sc_df: pd.DataFrame) -> go.Figure:
    """Sunburst: Environment → Scenario → Requirement count."""
    fig = px.sunburst(
        env_sc_df,
        path=["environment", "scenario"],
        values="req_count",
        title="Environment → Scenario Hierarchy (Requirements Covered)",
        hover_data={"req_count": True},
        color="req_count",
        color_continuous_scale="Blues",
    )
    return fig


def chart_scenario_clusters(
    scenarios: list,
    labels: np.ndarray,
    coords: np.ndarray,
    reuse_df: pd.DataFrame,
) -> go.Figure:
    """Scatter plot of scenario clusters with requirement count on hover."""
    plot_df = pd.DataFrame({
        "scenario": scenarios,
        "pca_x": coords[:, 0],
        "pca_y": coords[:, 1],
        "cluster": [f"Cluster {l}" for l in labels],
    }).merge(reuse_df[["scenario", "req_count", "req_ids"]], on="scenario", how="left")
    plot_df["req_count"] = plot_df["req_count"].fillna(0).astype(int)
    plot_df["req_ids"] = plot_df["req_ids"].fillna("")

    fig = px.scatter(
        plot_df,
        x="pca_x",
        y="pca_y",
        color="cluster",
        hover_name="scenario",
        hover_data={"pca_x": False, "pca_y": False, "req_count": True, "req_ids": True, "cluster": True},
        title="Scenario Clusters (Character N-Gram TF-IDF + PCA)",
        labels={"pca_x": "PC 1", "pca_y": "PC 2"},
    )
    fig.update_traces(marker_size=10)
    return fig


def chart_req_clusters(
    req_ids: list,
    req_texts: list,
    labels: np.ndarray,
    coords: np.ndarray,
    df: pd.DataFrame,
) -> go.Figure:
    """Scatter plot of requirement clusters with full text on hover."""
    scenario_counts = df.groupby("req_id")["scenario"].nunique().reset_index(name="scenario_count")

    plot_df = pd.DataFrame({
        "req_id": req_ids,
        "req_text": req_texts,
        "pca_x": coords[:, 0],
        "pca_y": coords[:, 1],
        "cluster": [f"Cluster {l}" for l in labels],
    }).merge(scenario_counts, on="req_id", how="left")
    plot_df["scenario_count"] = plot_df["scenario_count"].fillna(0).astype(int)

    fig = px.scatter(
        plot_df,
        x="pca_x",
        y="pca_y",
        color="cluster",
        hover_name="req_id",
        hover_data={
            "pca_x": False,
            "pca_y": False,
            "req_text": True,
            "scenario_count": True,
            "cluster": True,
        },
        title="Requirement Clusters (Word TF-IDF on Requirement Text + PCA)",
        labels={"pca_x": "PC 1", "pca_y": "PC 2"},
    )
    fig.update_traces(marker_size=10)
    return fig


def chart_cosine_similarity_heatmap(
    sim_matrix: np.ndarray,
    labels: list,
    title: str,
) -> go.Figure:
    """Pairwise cosine similarity heatmap for scenarios or requirements."""
    fig = go.Figure(
        go.Heatmap(
            z=np.round(sim_matrix, 3),
            x=labels,
            y=labels,
            colorscale="RdBu",
            zmid=0,
            hovertemplate="%{y} vs %{x}<br>Similarity: %{z:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_tickangle=-45,
        height=max(400, len(labels) * 40 + 100),
    )
    return fig


# === SECTION 9: REPORT GENERATION ===

def save_charts(figures: dict, charts_dir: str) -> None:
    """Write each figure to {charts_dir}/{name}.html using CDN-linked Plotly JS."""
    Path(charts_dir).mkdir(parents=True, exist_ok=True)
    for name, fig in figures.items():
        out_path = Path(charts_dir) / f"{name}.html"
        fig.write_html(str(out_path), include_plotlyjs="cdn")
        print(f"  Chart saved: {out_path}")


# === SECTION 10: MAIN ORCHESTRATOR + CLI ===

def build_visualizations(df: pd.DataFrame, config: dict) -> dict:
    """
    Orchestrate all chart construction. Returns dict of chart_name -> Figure.
    Skips clustering gracefully when not enough unique items.
    """
    not_mapped = config["output"]["not_mapped_value"]
    n_clusters = config["clustering"]["n_clusters"]
    random_state = config["clustering"]["random_state"]

    figures = {}

    # --- Data prep ---
    coverage_matrix = build_coverage_matrix(df, not_mapped)
    reuse_df = build_scenario_reuse_df(df, not_mapped)
    env_sc_df = build_env_scenario_df(df, not_mapped)

    # --- Basic charts ---
    if not coverage_matrix.empty:
        figures["coverage_heatmap"] = chart_coverage_heatmap(coverage_matrix)

    if not reuse_df.empty:
        figures["scenario_reuse_bar"] = chart_scenario_reuse_bar(reuse_df)

    if not env_sc_df.empty:
        figures["env_scenario_sunburst"] = chart_env_scenario_sunburst(env_sc_df)

    # --- Scenario clustering ---
    unique_scenarios = reuse_df["scenario"].tolist() if not reuse_df.empty else []
    effective_k_scen = min(n_clusters, len(unique_scenarios) - 1) if len(unique_scenarios) > 1 else 0

    if effective_k_scen >= 2:
        X_scen, _ = compute_scenario_vectors(unique_scenarios)
        scen_labels = cluster_kmeans(X_scen, effective_k_scen, random_state)
        scen_coords = project_pca_2d(X_scen)
        scen_sim = compute_cosine_similarity_matrix(X_scen)

        figures["scenario_clusters"] = chart_scenario_clusters(
            unique_scenarios, scen_labels, scen_coords, reuse_df
        )
        figures["scenario_similarity"] = chart_cosine_similarity_heatmap(
            scen_sim, unique_scenarios, "Scenario-to-Scenario Cosine Similarity"
        )
    else:
        print(f"  Skipping scenario clustering: only {len(unique_scenarios)} unique scenario(s), need ≥ 3.")

    # --- Requirement clustering ---
    req_df = df.drop_duplicates(subset=["req_id"])[["req_id", "req_text"]].dropna()
    unique_req_ids = req_df["req_id"].tolist()
    unique_req_texts = req_df["req_text"].tolist()
    effective_k_req = min(n_clusters, len(unique_req_ids) - 1) if len(unique_req_ids) > 1 else 0

    if effective_k_req >= 2:
        X_req, _ = compute_req_vectors(unique_req_texts)
        req_labels = cluster_kmeans(X_req, effective_k_req, random_state)
        req_coords = project_pca_2d(X_req)
        req_sim = compute_cosine_similarity_matrix(X_req)

        figures["req_clusters"] = chart_req_clusters(
            unique_req_ids, unique_req_texts, req_labels, req_coords, df
        )
        figures["req_similarity"] = chart_cosine_similarity_heatmap(
            req_sim, unique_req_ids, "Requirement-to-Requirement Text Similarity"
        )
    else:
        print(f"  Skipping requirement clustering: only {len(unique_req_ids)} unique requirement(s), need ≥ 3.")

    return figures


def main():
    parser = argparse.ArgumentParser(description="RVTM Processor — normalize and visualize an RVTM file.")
    parser.add_argument("--config", default="rvtm_config.json", help="Path to JSON config file")
    args = parser.parse_args()

    print(f"\nLoading config: {args.config}")
    config = load_config(args.config)

    print(f"Reading RVTM: {config['rvtm']['input_file']}")
    df_raw = read_rvtm(config)
    print(f"  Source rows: {len(df_raw)}")

    print("Normalizing...")
    df_normalized = normalize_rvtm(df_raw, config)
    print(f"  Normalized rows: {len(df_normalized)}")

    output_path = config["output"]["output_file"]
    print(f"Writing output...")
    write_normalized(df_normalized, output_path)

    print("Building visualizations...")
    figures = build_visualizations(df_normalized, config)

    charts_dir = config["output"]["charts_dir"]
    print(f"Saving charts to: {charts_dir}/")
    save_charts(figures, charts_dir)

    print(f"\nDone. {len(figures)} chart(s) generated.")


if __name__ == "__main__":
    main()
