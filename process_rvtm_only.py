# process_rvtm_only.py
# Processes an RVTM CSV file, normalizes it to one row per (requirement, environment, scenario),
# and writes the result to a CSV. No charts, no clustering. Standard library + pandas only.
#
# Usage: python process_rvtm_only.py --config rvtm_config.json

# === SECTION 1: IMPORTS ===

import re
import json
import argparse

import pandas as pd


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

    skip = list(range(header_row - 1))
    df = pd.read_csv(input_file, header=0, skiprows=skip)

    rename = {
        col_map["requirement_id"]: "req_id",
        col_map["req_text"]: "req_text",
        col_map["environment"]: "environment",
        col_map["scenario"]: "scenario",
        col_map["pass_status"]: "pass_status",
    }
    df = df.rename(columns=rename)
    df = df[["req_id", "req_text", "environment", "scenario", "pass_status"]]
    df = df.dropna(how="all").reset_index(drop=True)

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
            candidate_norm = normalize_str(str(candidate_env))
            for env_token in split_envs:
                if normalize_str(env_token) == candidate_norm:
                    return env_token
    return raw_env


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

    if not split_envs and not split_scenarios:
        return [make_row(not_mapped, not_mapped)]

    if split_envs and not split_scenarios:
        return [make_row(e, not_mapped) for e in split_envs]

    if not split_envs and split_scenarios:
        return [make_row(not_mapped, s) for s in split_scenarios]

    rows = []
    for scen in split_scenarios:
        if scenario_env_mapping:
            env = resolve_env_for_scenario(scen, scenario_env_mapping, split_envs, raw_env)
        else:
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
    if df["coverage_status"].isna().all():
        df = df.drop(columns=["coverage_status"])
    return df.reset_index(drop=True)


# === SECTION 5: FILE OUTPUT ===

def write_normalized(df: pd.DataFrame, output_path: str) -> None:
    """Write normalized DataFrame to CSV."""
    df.to_csv(output_path, index=False)
    print(f"  Normalized file written: {output_path}")


# === SECTION 6: MAIN ORCHESTRATOR + CLI ===

def main():
    parser = argparse.ArgumentParser(description="RVTM Processor — normalize an RVTM CSV (no charts).")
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
    print("Writing output...")
    write_normalized(df_normalized, output_path)

    print("\nDone.")


if __name__ == "__main__":
    main()
