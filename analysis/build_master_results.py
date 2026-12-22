"""
Consolidate finalized shortest-path interdiction evaluation results.

Run from the journal repository:

    python analysis/build_master_results.py \
        --source ~/ED-Allen-NPS-Thesis/results

Original evaluation files are never modified.
"""

import argparse
import re
from itertools import product
from pathlib import Path

import pandas as pd
from verify_evaluation_results import (
    add_source_arguments,
    resolve_sources,
    graph_expectations,
    validate_csv_identity,
    preferred_folder,
)


# ------------------------------------------------------
# EXPERIMENTAL CONFIGURATION
# ------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[1]

MODELS = (
    "tropical_v2",
    "edge_transformer",
    "gnn",
)

SEEDS = (1, 2, 3, 4, 5)

PRIMARY_DISTRIBUTIONS = (
    "onein_reps100",
    "onein_filtered",
    "mixed_55_15_reps100_corrected",
    "mixed_60_10_reps100_corrected",
    "mixed_55_15_filtered_reps100_corrected",
    "mixed_filtered_corrected",
    "mixed_filtered_graphloss",
    "mixed_filtered_normmax",
)

SPECIALIZED_DISTRIBUTIONS = {
    "wood_only_6000": (
        ("wood", "unspecified"),
        ("wood_exp", "unspecified"),
    ),
    "external_only_6000": (
        ("external", "unspecified"),
    ),
}

DISTRIBUTIONS = (
    *PRIMARY_DISTRIBUTIONS,
    *SPECIALIZED_DISTRIBUTIONS,
)

EVALUATIONS = (
    "wood_exp",
    "value_ood",
    "ood_size",
    "id_new",
    "external",
    "wood",
)

EXPECTED_EVALUATIONS = (
    ("id_new", "unfiltered"),
    ("id_new", "filtered"),
    ("ood_size", "unfiltered"),
    ("ood_size", "filtered"),
    ("value_ood", "unfiltered"),
    ("value_ood", "filtered"),
    ("wood", "unspecified"),
    ("wood_exp", "unspecified"),
    ("external", "unspecified"),
)

REQUIRED_METRICS = (
    "objective_gap",
    "candidate_objective_gap",
    "candidate_search_time",
    "hybrid_total_time",
    "attack_limit",
    "candidate_pool_size",
)

EXPERIMENT_KEYS = [
    "model",
    "training_distribution",
    "training_seed",
    "evaluation",
    "evaluation_condition",
    "candidate_config",
]


# ------------------------------------------------------
# FILENAME PARSING
# ------------------------------------------------------

def parse_filename(path):

    model_pattern = "|".join(map(re.escape, MODELS))
    eval_pattern = "|".join(map(re.escape, EVALUATIONS))
    dist_pattern = "|".join(
        map(re.escape, sorted(DISTRIBUTIONS, key=len, reverse=True))
    )

    pattern = (
        rf"evaluation_results_"
        rf"(?P<model>{model_pattern})_"
        rf"shortest_path_"
        rf"(?P<evaluation>{eval_pattern})_"
        rf"(?P<distribution>{dist_pattern})"
        rf"(?:_v(?P<seed>\d+))?"
        rf"(?:_eval_(?P<condition>filtered|unfiltered))?"
        rf"(?:_candidate(?P<extra>3|4|5))?"
    )

    match = re.fullmatch(pattern, path.stem)

    if match is None:
        return None

    values = match.groupdict()

    distribution = values["distribution"]
    extra = values["extra"]

    seed = int(values["seed"] or 1)

    return {
        "model": values["model"],
        "training_distribution": distribution,
        "training_seed": seed,
        "evaluation": values["evaluation"],
        "evaluation_condition": (
            values["condition"] or "unspecified"
        ),
        "candidate_config": (
            f"candidate{extra}" if extra else "default"
        ),
        "experiment_group": "primary",
    }


# ------------------------------------------------------
# EXPECTED EXPERIMENTS
# ------------------------------------------------------

def expected_experiments():

    expected = []

    def add(model, distribution, seed, evaluation,
            condition, candidate):

        expected.append({
            "model": model,
            "training_distribution": distribution,
            "training_seed": seed,
            "evaluation": evaluation,
            "evaluation_condition": condition,
            "candidate_config": candidate,
        })

    # Original eight configurations.
    for model, distribution, seed, pair in product(
        MODELS,
        PRIMARY_DISTRIBUTIONS,
        SEEDS,
        EXPECTED_EVALUATIONS,
    ):
        evaluation, condition = pair

        add(
            model, distribution, seed,
            evaluation, condition, "default"
        )

    # Specialized training.
    for distribution, evaluations in (
        SPECIALIZED_DISTRIBUTIONS.items()
    ):
        for model, seed, pair in product(
            MODELS, SEEDS, evaluations
        ):
            evaluation, condition = pair

            add(
                model, distribution, seed,
                evaluation, condition, "default"
            )

    # Candidate pool sensitivity.
    for model, seed, pair, extra in product(
        MODELS,
        SEEDS,
        EXPECTED_EVALUATIONS,
        (3, 5),
    ):
        evaluation, condition = pair

        add(
            model,
            "mixed_filtered_corrected",
            seed,
            evaluation,
            condition,
            f"candidate{extra}",
        )

    return pd.DataFrame(expected)


# ------------------------------------------------------
# DATA VALIDATION
# ------------------------------------------------------

def validate_result(df, metadata, path):

    if df.empty:
        raise ValueError("Empty evaluation CSV")

    # Check filename against CSV contents.
    for column, expected in (
        ("model_type", metadata["model"]),
        ("eval_mode", metadata["evaluation"]),
    ):
        if column not in df.columns:
            raise ValueError(f"Missing column: {column}")

        if not df[column].eq(expected).all():
            raise ValueError(
                f"Filename/content mismatch: {column}"
            )

    missing = [
        column for column in REQUIRED_METRICS
        if column not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing required metrics: {missing}")

    # Verify that analysis metrics are numeric and nonmissing.
    for column in REQUIRED_METRICS:

        df[column] = pd.to_numeric(
            df[column], errors="raise"
        )

        if df[column].isna().any():
            raise ValueError(
                f"Missing values in metric: {column}"
            )

    # Check duplicate graph-budget observations.
    key = ["graph_seed", "attack_limit"]

    if all(column in df.columns for column in key):

        for extra in (
            "source_original",
            "sink_original",
            "source",
            "sink",
            "replication",
            "wood_rows",
            "wood_cols",
            "network_name",
        ):
            if (
                extra in df.columns
                and df[extra].notna().any()
            ):
                key.append(extra)

        duplicates = df.duplicated(subset=key).sum()

        if duplicates:
            raise ValueError(
                f"{duplicates} possible duplicate rows on {key}"
            )

    # Verify explicitly identified candidate configurations.
    candidate = metadata["candidate_config"]

    if candidate.startswith("candidate"):

        extra = int(candidate.replace("candidate", ""))

        expected_pool = df["attack_limit"] + extra

        if (df["candidate_pool_size"] > expected_pool).any():
            raise ValueError(
                f"Candidate pool exceeds K+{extra}"
            )

    # Attach experimental metadata.
    metadata = {
        **metadata,
        "source_file": path.name,
        "result_folder": path.parent.name,
    }

    for column, value in metadata.items():

        if column in df.columns:

            if not df[column].eq(value).all():
                raise ValueError(
                    f"Conflicting metadata: {column}"
                )

        else:
            df[column] = value

    return df


# ------------------------------------------------------
# MASTER DATASET CONSTRUCTION
# ------------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    add_source_arguments(parser)

    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "results",
        help="Output directory for consolidated results",
    )

    args = parser.parse_args()

    source, graph_dir, training_root = resolve_sources(args)
    output = args.output.expanduser().resolve()

    if not source.is_dir():
        raise FileNotFoundError(source)

    output.mkdir(parents=True, exist_ok=True)

    audit_dir = output / "audit"
    audit_dir.mkdir(exist_ok=True)

    # Fail before importing CSVs if the graph collections overlap with training.
    expectations = graph_expectations(graph_dir, training_root)
    expected = expected_experiments()
    expected_keys = set(expected[EXPERIMENT_KEYS].itertuples(index=False, name=None))
    final_dir = source / "final_results"

    paths = sorted(
        list(source.glob("evaluation_results_*.csv"))
        + list(final_dir.glob("evaluation_results_*.csv"))
    )

    frames = []
    inventory = []
    problems = []

    reference_columns = None
    reference_order = None

    print(f"Source directory: {source}")
    print(f"Evaluation files found: {len(paths):,}")

    for path in paths:

        metadata = parse_filename(path)

        if metadata is None:

            inventory.append({
                "filename": path.name,
                "result_folder": path.parent.name,
                "status": "excluded",
                "reason": "Historical or unrecognized experiment",
            })

            continue

        key = tuple(metadata[k] for k in EXPERIMENT_KEYS)
        if key not in expected_keys:
            inventory.append({
                "filename": path.name,
                "result_folder": path.parent.name,
                **metadata,
                "status": "excluded",
                "reason": "Experiment not in final design",
            })
            continue

        expected_folder = preferred_folder(source, metadata)

        if path.parent != expected_folder:

            inventory.append({
                "filename": path.name,
                "result_folder": path.parent.name,
                **metadata,
                "status": "excluded",
                "reason": "Nonfinal result location",
            })

            continue

        try:

            df = pd.read_csv(path, low_memory=False)

            df = validate_result(df, metadata, path)
            validate_csv_identity(df, metadata, expectations)

            # Compare the complete schema.
            columns = set(df.columns)

            if reference_columns is None:

                reference_columns = columns
                reference_order = df.columns.tolist()

            elif columns != reference_columns:

                raise ValueError(
                    f"Schema mismatch. "
                    f"Missing: {sorted(reference_columns - columns)}; "
                    f"Extra: {sorted(columns - reference_columns)}"
                )

            df = df.reindex(columns=reference_order)

            frames.append(df)

            inventory.append({
                "filename": path.name,
                "result_folder": path.parent.name,
                **metadata,
                "status": "imported",
                "reason": "",
                "rows": len(df),
                "columns": len(df.columns),
            })

            if len(frames) % 100 == 0:
                print(f"Validated {len(frames):,} files")

        except Exception as exc:

            problems.append({
                "filename": path.name,
                "issue": "validation_error",
                "details": str(exc),
            })

            inventory.append({
                "filename": path.name,
                "result_folder": path.parent.name,
                **metadata,
                "status": "error",
                "reason": str(exc),
            })

    # --------------------------------------------------
    # COMPLETENESS AUDIT
    # --------------------------------------------------

    inventory_df = pd.DataFrame(inventory)

    inventory_df.to_csv(
        audit_dir / "file_inventory.csv",
        index=False,
    )

    imported = inventory_df[
        inventory_df["status"].eq("imported")
    ].copy() if not inventory_df.empty else pd.DataFrame()

    if imported.empty:
        imported = pd.DataFrame(columns=EXPERIMENT_KEYS)

    duplicates = imported[
        imported.duplicated(
            subset=EXPERIMENT_KEYS,
            keep=False,
        )
    ]

    duplicates.to_csv(
        audit_dir / "duplicate_experiments.csv",
        index=False,
    )

    expected = expected_experiments()

    completeness = expected.merge(
        imported[EXPERIMENT_KEYS].drop_duplicates(),
        on=EXPERIMENT_KEYS,
        how="left",
        indicator=True,
    )

    missing = completeness[
        completeness["_merge"].eq("left_only")
    ].drop(columns="_merge")

    missing.to_csv(
        audit_dir / "missing_experiments.csv",
        index=False,
    )

    pd.DataFrame(
        problems,
        columns=["filename", "issue", "details"],
    ).to_csv(
        audit_dir / "data_quality_issues.csv",
        index=False,
    )

    # --------------------------------------------------
    # FINAL VERIFICATION
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("MASTER RESULTS AUDIT")
    print("=" * 60)

    print(f"Expected experiments: {len(expected):,}")
    print(f"Imported experiments: {len(imported):,}")
    print(f"Missing experiments:  {len(missing):,}")
    print(f"Duplicate entries:    {len(duplicates):,}")
    print(f"Validation errors:    {len(problems):,}")

    # Preserve the authoritative dataset only when
    # all required checks have passed.
    if (
        not frames
        or not missing.empty
        or not duplicates.empty
        or problems
    ):
        raise SystemExit(
            "\nAudit failed. Review reports before exporting."
        )

    master = pd.concat(
        frames,
        ignore_index=True,
    )

    metadata_columns = [
        "model",
        "training_distribution",
        "training_seed",
        "evaluation",
        "evaluation_condition",
        "candidate_config",
        "experiment_group",
        "result_folder",
        "source_file",
    ]

    master = master[
        metadata_columns
        + [
            column for column in master.columns
            if column not in metadata_columns
        ]
    ]

    master_path = output / "final_results.parquet"

    # Only replace the authoritative Parquet after a successful complete write.
    temporary_path = master_path.with_suffix(".parquet.tmp")
    master.to_parquet(
        temporary_path,
        index=False,
        compression="zstd",
    )
    temporary_path.replace(master_path)

    print(f"\nTotal observations: {len(master):,}")
    print(f"Total columns:      {len(master.columns):,}")

    print(
        "\nObservations by training distribution:\n"
        + master.groupby(
            "training_distribution"
        ).size().to_string()
    )

    print(f"\nMaster dataset: {master_path}")

    print(
        f"File size: "
        f"{master_path.stat().st_size / 1024**2:.2f} MB"
    )

    print(f"Audit reports: {audit_dir}")
    print("Original evaluation files were not modified.")


if __name__ == "__main__":
    main()

