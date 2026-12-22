"""Verify synthetic graph independence and CSV provenance before consolidation.

Run from the journal repository:
    python analysis/verify_evaluation_results.py --source ~/ED-Allen-NPS-Thesis/results

Only load trusted evaluation pickle files from your own repository.
"""
import argparse
from collections import Counter, deque
from hashlib import sha256
import json
from pathlib import Path
import pickle

import pandas as pd

TRAINING_DISTRIBUTIONS = (
    "onein_reps100", "onein_filtered",
    "mixed_55_15_reps100_corrected", "mixed_60_10_reps100_corrected",
    "mixed_55_15_filtered_reps100_corrected", "mixed_filtered_corrected",
)

REPLACED_MODES = {"id_new", "value_ood"}
SYNTHETIC_MODES = REPLACED_MODES | {"ood_size"}
ID_SETTINGS = {(n, n*r) for n in (30, 50, 75) for r in (2, 3, 4, 6)}
OOD_SETTINGS = {(n, int(n*r)) for n in (100, 200, 400, 600)
                for r in (2, 2.5, 3, 4, 5, 6, 8)}
IDENTITY_COLUMNS = (
    "graph_seed", "attack_limit", "n_nodes", "n_edges",
    "replication", "source", "sink",
)


def topology_signature(n, s, t, arcs):
    """Hash canonical directed arc sets, independent of arc iteration order."""
    return sha256(repr((int(n), int(s), int(t),
                        sorted((int(u), int(v)) for u, v in arcs)))
                  .encode("utf-8")).hexdigest()


def minimum_hops(G, s, t):
    queue = deque([(s, 0)])
    seen = {s}
    while queue:
        u, depth = queue.popleft()
        if u == t:
            return depth
        for v in G.successors(u):
            if v not in seen:
                seen.add(v)
                queue.append((v, depth + 1))
    raise ValueError("No directed source-to-sink path")


def load_training_signatures(training_root):
    seeds, signatures = set(), set()
    for distribution in TRAINING_DISTRIBUTIONS:
        path = training_root / f"training_data_shortest_path_{distribution}.json"
        with path.open() as f:
            rows = json.load(f)
        by_seed = {}
        for row in rows:
            by_seed.setdefault(int(row["graph_seed"]), row)
        if len(rows) != 6000 or len(by_seed) != 1200:
            raise ValueError(f"{path.name}: expected 6000 samples, 1200 graphs")
        seeds.update(by_seed)
        signatures.update(
            topology_signature(x["n_nodes"], x["source"], x["sink"],
                               zip(x["u"], x["v"]))
            for x in by_seed.values()
        )
        print(f"Training audit: {distribution}: {len(by_seed)} graphs", flush=True)
    return seeds, signatures


def graph_expectations(graph_dir, training_root):
    """Return expected graph-budget identities for all six synthetic collections."""
    train_seeds, train_topologies = load_training_signatures(training_root)
    expectations = {}
    for mode in sorted(SYNTHETIC_MODES):
        for condition in ("filtered", "unfiltered"):
            suffix = "_filtered" if condition == "filtered" else ""
            path = graph_dir / f"shortest_path_{mode}{suffix}_graphs.pkl"
            with path.open("rb") as f:
                graphs = pickle.load(f)
            settings = OOD_SETTINGS if mode == "ood_size" else ID_SETTINGS
            expected_counts = Counter({setting: 30 for setting in settings})
            counts = Counter((int(g["n"]), int(g["m"])) for g in graphs)
            if counts != expected_counts:
                raise ValueError(f"{path.name}: wrong network configuration counts")

            seeds, identities, config_reps = set(), [], set()
            seen_topologies = set()
            low, high = (11, 50) if mode == "value_ood" else (1, 10)
            for g in graphs:
                G = g["G"]
                seed, n, m, rep, s, t = (
                    int(g[k]) for k in ("seed", "n", "m", "rep", "s", "t")
                )
                if seed in seeds or (n, m, rep) in config_reps:
                    raise ValueError(f"{path.name}: duplicate evaluation graph identity")
                seeds.add(seed)
                config_reps.add((n, m, rep))
                if seed in train_seeds:
                    raise ValueError(f"{path.name}: training seed collision {seed}")
                if G.number_of_nodes() != n or G.number_of_edges() != m:
                    raise ValueError(f"{path.name}: graph dimensions mismatch")
                if s == t or not G.has_node(s) or not G.has_node(t):
                    raise ValueError(f"{path.name}: invalid endpoint metadata")
                hops = minimum_hops(G, s, t)
                if "hop_threshold" in g and hops < int(g["hop_threshold"]):
                    raise ValueError(f"{path.name}: filter threshold violated")
                topology = topology_signature(n, s, t, G.edges())
                if topology in train_topologies:
                    raise ValueError(f"{path.name}: topology duplicated from training, seed {seed}")
                if mode in REPLACED_MODES and topology in seen_topologies:
                    raise ValueError(f"{path.name}: duplicate topology within replacement collection")
                seen_topologies.add(topology)
                for _, _, attrs in G.edges(data=True):
                    for key in ("dist", "penalty"):
                        value = attrs[key]
                        if not low <= value <= high or int(value) != value:
                            raise ValueError(f"{path.name}: {key} outside integer range")
                for k in range(1, 6):
                    identities.append((seed, k, n, m, rep, s, t))

            if config_reps != {(n, m, rep) for n, m in settings for rep in range(30)}:
                raise ValueError(f"{path.name}: incomplete replications")
            expectations[(mode, condition)] = pd.MultiIndex.from_tuples(
                identities, names=IDENTITY_COLUMNS
            )
            print(f"Graph audit PASS: {path.name}: {len(graphs)} graphs, "
                  f"{len(identities)} graph-budget instances, no training overlap",
                  flush=True)
    return expectations


def validate_csv_identity(df, metadata, expectations):
    """Require exact one-to-one correspondence with the current graph collection."""
    mode = metadata["evaluation"]
    condition = metadata["evaluation_condition"]
    if mode not in SYNTHETIC_MODES:
        expected_rows = {"wood": 240, "wood_exp": 240, "external": 450}[mode]
        if len(df) != expected_rows:
            raise ValueError(f"Expected {expected_rows} rows, found {len(df)}")
        return
    expected = expectations[(mode, condition)]
    missing_columns = set(IDENTITY_COLUMNS) - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing graph identity columns: {sorted(missing_columns)}")
    keys = df.loc[:, list(IDENTITY_COLUMNS)].copy()
    for column in IDENTITY_COLUMNS:
        values = pd.to_numeric(keys[column], errors="raise")
        if values.isna().any() or not (values % 1 == 0).all():
            raise ValueError(f"Noninteger or missing graph identity: {column}")
        keys[column] = values.astype("int64")
    actual = pd.MultiIndex.from_frame(keys)
    missing = expected.difference(actual)
    unexpected = actual.difference(expected)
    if (len(actual) != len(expected) or actual.has_duplicates
            or len(missing) or len(unexpected)):
        raise ValueError(
            f"Current graph-budget identity mismatch: expected={len(expected)}, "
            f"actual={len(actual)}, missing={len(missing)}, "
            f"unexpected={len(unexpected)}, duplicates={actual.duplicated().sum()}; "
            f"example unexpected={list(unexpected[:2])}"
        )
    extra = {"default": 4, "candidate3": 3, "candidate4": 4,
             "candidate5": 5}[metadata["candidate_config"]]
    pool = pd.to_numeric(df["candidate_pool_size"], errors="raise")
    if not pool.eq(keys["attack_limit"] + extra).all():
        raise ValueError(f"Synthetic candidate pool differs from K+{extra}")


def preferred_folder(source, metadata):
    """New ID/value CSVs are always in results/, never old final_results/."""
    if metadata["evaluation"] in REPLACED_MODES:
        return source
    if metadata["training_distribution"] in ("onein_filtered", "onein_reps100"):
        return source / "final_results"
    return source


def add_source_arguments(parser):
    parser.add_argument("--source", type=Path, required=True,
                        help="Directory containing the evaluation CSVs")
    parser.add_argument("--graph-dir", type=Path,
                        help="Defaults to SOURCE/../evaluation_graphs")
    parser.add_argument("--training-root", type=Path,
                        help="Defaults to SOURCE/.. (thesis repository root)")


def resolve_sources(args):
    source = args.source.expanduser().resolve()
    graph_dir = (args.graph_dir or source.parent / "evaluation_graphs").expanduser().resolve()
    training_root = (args.training_root or source.parent).expanduser().resolve()
    return source, graph_dir, training_root


def main():
    # The builder provides the single source of truth for expected experiments.
    from build_master_results import parse_filename, expected_experiments, EXPERIMENT_KEYS

    parser = argparse.ArgumentParser(description=__doc__)
    add_source_arguments(parser)
    args = parser.parse_args()
    source, graph_dir, training_root = resolve_sources(args)
    expectations = graph_expectations(graph_dir, training_root)
    expected = expected_experiments()
    expected = expected[expected["evaluation"].isin(SYNTHETIC_MODES)]
    expected_keys = set(expected[EXPERIMENT_KEYS].itertuples(index=False, name=None))
    seen, issues = set(), []
    paths = sorted(list(source.glob("evaluation_results_*.csv"))
                   + list((source / "final_results").glob("evaluation_results_*.csv")))
    for path in paths:
        meta = parse_filename(path)
        if meta is None or path.parent != preferred_folder(source, meta):
            continue
        key = tuple(meta[k] for k in EXPERIMENT_KEYS)
        if key not in expected_keys:
            continue
        try:
            if key in seen:
                raise ValueError("Duplicate experiment")
            seen.add(key)
            df = pd.read_csv(path, usecols=[*IDENTITY_COLUMNS, "candidate_pool_size"])
            validate_csv_identity(df, meta, expectations)
        except Exception as exc:
            issues.append((str(path), str(exc)))

    missing = expected_keys - seen
    print(f"Expected synthetic result files: {len(expected_keys):,}")
    print(f"Located: {len(seen):,}; missing: {len(missing):,}; failed: {len(issues):,}")
    for path, issue in issues[:20]:
        print(f"FAIL {path}: {issue}")
    for key in sorted(missing)[:20]:
        print(f"MISSING {key}")
    if missing or issues:
        raise SystemExit("Verification failed; do not consolidate.")
    print("PASS: all expected synthetic evaluation CSVs match the current graph files.")


if __name__ == "__main__":
    main()
