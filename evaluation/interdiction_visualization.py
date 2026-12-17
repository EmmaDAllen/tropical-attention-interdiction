"""
Created on Thu May 14 07:09:23 2026

@author: emmallen
"""

"""Journal visualization of one fixed shortest-path interdiction instance.

Compare the original network, direct top-K prediction, exhaustive search
within the top-(K+extra) eligible arcs, and the exact MIP benchmark.
All panels use the same graph layout. Save PDF and PNG without a display.
"""


import os
from matplotlib.lines import Line2D
import torch
import argparse
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pickle

from data.interdiction_data import sample_to_tensors
from optimization.mip import solve_instance

from evaluation.evaluate import candidate_search, evaluate_attack_objective
from models.tropical_attention import TropicalInterdictionModel
from models.standard_transformer import StandardTransformerInterdictionModel
from models.gnn import GNNInterdictionModel
from models.edge_bias_transformer import EdgeBiasTransformerInterdictionModel
from models.tropical_attention_V2 import TropicalInterdictionModel as TropicalInterdictionModelV2

# Shortest-path interdiction uses eight edge-level input features.
PROBLEM_INPUT_DIMS = {"shortest_path": 8}

def get_model(model_type, problem_type, device):

    """Construct the model architecture used by the saved checkpoint.

    Parameters
    model_type : str = Neural-network architecture to construct.

    problem_type : str = Network-interdiction problem being visualized.

    device : str or torch.device = CPU or CUDA device on which the model will run.

    Returns
    torch.nn.Module = Initialized model moved onto the requested device.

    Raises
    ValueError = If the model or problem type is not recognized."""

    
    # confirm that the selected problem has a known feature dimension
    # without this check, the input projection would be constructed with
    # an undefined number of input features
    if problem_type not in PROBLEM_INPUT_DIMS:
        raise ValueError(f"Unknown problem type: {problem_type}")
 
    # retrieve the number of edge features used by the selected interdiction problem
    input_dim = PROBLEM_INPUT_DIMS[problem_type]
 
    # all Transformer-style models use the same hidden dimension, attention-head count, 
    # number of layers, and dropout probability = holding these settings constant makes 
    # the model comparison more controlled.
 
    # tropical attention model with edge bias
    if model_type == "tropical":
        # construct Tropical Attention Transformer
        return TropicalInterdictionModel(
            input_dim=input_dim,d_model=64,n_heads=4,num_layers=2,dropout=0.1,device=device,use_edge_bias=True
        ).to(device)
 
    # standard transformer model without edge bias
    elif model_type == "transformer":
        # construct the standard Transformer baseline
        return StandardTransformerInterdictionModel(
            input_dim=input_dim,d_model=64,n_heads=4,num_layers=2,dropout=0.1
        ).to(device)
 
    # gnn model 
    elif model_type == "gnn":
        # construct the edge-to-edge message-passing GNN baseline
        return GNNInterdictionModel(
            input_dim=input_dim,d_model=64,num_layers=2
        ).to(device)
 
    # edge bias transformer model
    elif model_type == "edge_transformer":
        # construct the Transformer with additive graph-structure bias
        return EdgeBiasTransformerInterdictionModel(
            input_dim=input_dim,d_model=64,n_heads=4,num_layers=2,dropout=0.1
        ).to(device)
 
    # version 2 tropical attention model with edge bias and slightly different architecture
    elif model_type == "tropical_v2":
        # construct Tropical Attention Transformer Version 2
        return TropicalInterdictionModelV2(
            input_dim=input_dim,d_model=64,n_heads=4,num_layers=2,device=device,dropout=0.1,use_edge_bias=True
        ).to(device)
 
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def validate_attack_list(sample, attack_list):

    """Confirm that an attack vector aligns with the sample edge ordering.

    Parameters
    sample : dict = Graph sample containing the ordered u and v edge lists.

    attack_list : sequence = Binary interdiction decision aligned with those edge lists.

    Raises
    ValueError = If the attack vector length does not equal the number of edges
    or contains values other than zero and one."""

    # The u list contains one entry per directed edge.
    num_edges = len(sample["u"])

    # Every edge must have exactly one corresponding attack label.
    if len(attack_list) != num_edges:
        raise ValueError(f"Attack vector contains {len(attack_list)} labels, "
            f"but the graph contains {num_edges} edges.")

    # Restrict the visualization to binary interdiction decisions.
    if any(value not in (0, 1) for value in attack_list):
        raise ValueError("Attack vector must contain only binary values 0 and 1.")


    

def graph_from_sample(sample, attack_list=None):

    """Reconstruct a directed graph after applying an interdiction vector.

    Add the edge-specific penalty to the distance of every interdicted arc.
    Interdicted arcs remain in the network.

    Parameters
    sample : dict = Solved graph sample containing ordered edge lists and edge attributes.

    attack_list : sequence, optional
        Binary attack decision aligned with the stored edge ordering.
        When omitted, no edges are interdicted.

    Returns
    networkx.DiGraph = Reconstructed graph with post-attack attributes."""

    # create a new directed graph so the original graph is not modified
    G = nx.DiGraph()

    # when no attack vector is supplied, construct an all-zero vector
    # representing the original, uninterdicted network
    if attack_list is None:
        attack_list = [0] * len(sample["u"])

    # ensure that the attack vector aligns with the sample edge lists
    validate_attack_list(sample,attack_list)

    # rebuild each directed edge in the same order used by the model,
    # MIP attack labels, and feature tensors
    for edge_index, (u, v) in enumerate(zip(sample["u"], sample["v"])):

        # binary interdiction decision for the current edge
        attack = attack_list[edge_index]

        # Store the original penalty and eligibility flag, and add the
        # penalty to the original distance only when the arc is interdicted.
        edge_data = {
            "penalty": sample["penalty"][edge_index],
            "interdictable": bool(sample["interdictable"][edge_index]),
            "dist": sample["dist"][edge_index] + sample["penalty"][edge_index] * attack,
        }

        # add the post-attack directed edge to the graph
        G.add_edge(u, v, **edge_data)

    return G




def path_edges_from_nodes(path_nodes):

    """Convert an ordered node path into its directed edge sequence."""

    # pair every path node with the node immediately following it
    return list(zip(path_nodes[:-1], path_nodes[1:]))





def solve_shortest_path_for_visualization(G, s, t):

    """Solve the shortest-path follower problem for one graph.

    Parameters
    G : networkx.DiGraph
        Directed graph whose dist attributes include any interdiction penalties.

    s : int = Source node.

    t : int = Sink node.

    Returns
    path_length : float = Shortest source-to-sink path length.

    path_edges : list[tuple] = Directed edges belonging to the selected shortest path.

    path_nodes : list = Ordered nodes belonging to the selected shortest path."""


    # compute one shortest source-to-sink node sequence
    path_nodes = nx.shortest_path(G,source=s,target=t,weight="dist")

    # convert the node sequence into directed edge tuples so the active
    # path can be highlighted in the figure
    path_edges = path_edges_from_nodes(path_nodes)

    # compute the total distance of that shortest path
    path_length = nx.shortest_path_length(G,source=s,target=t,weight="dist")

    return path_length, path_edges, path_nodes




def get_attack_edges(sample, attack_list):

    """Convert a binary attack vector into directed edge tuples.

    The attack vector and graph edge lists must use the same ordering."""

    # confirm one binary attack label exists for every graph edge
    validate_attack_list(sample,attack_list)

    # reconstruct the ordered graph edge list used throughout the
    # dataset and model pipeline
    edge_list = list(zip(sample["u"], sample["v"]))

    # return only edges where the attack label = 1 (interdicted)
    return [edge_list[i] for i, val in enumerate(attack_list) if val == 1]





def solve_follower_for_visualization(G, s, t, problem_type):

    """Solve the shortest-path follower problem and retain its objective,
    active arcs, and ordered node sequence for visualization."""

    if problem_type != "shortest_path":
        raise ValueError(f"Unknown problem type: {problem_type}")

    # Solve the follower problem using the post-interdiction distances.
    objective, active_edges, path_nodes = solve_shortest_path_for_visualization(G, s, t)

    return {"objective": objective, "active_edges": active_edges,
            "path_nodes": path_nodes}


def draw_panel(ax, G, pos, title, active_edges, attack_edges, s, t):

    """Draw one shortest-path interdiction comparison panel.

    Gray arcs represent the complete network.
    Blue solid arcs represent the shortest path.
    Red dashed arcs represent interdiction decisions.

    Source and sink nodes are distinguished by color.
    Nodes involved in the shortest path or interdiction
    decisions receive additional visual emphasis.
    """

    ax.set_title(title, fontsize=16, pad=15)

    # Identify nodes involved in the displayed solution.
    relevant_nodes = {s, t}

    for u, v in active_edges:
        relevant_nodes.update([u, v])

    for u, v in attack_edges:
        relevant_nodes.update([u, v])

    # Separate relevant nodes from background nodes.
    background_nodes = [
        u for u in G.nodes()
        if u not in relevant_nodes
    ]

    highlighted_nodes = [
        u for u in G.nodes()
        if u in relevant_nodes
    ]

    # Draw the complete network using faint background arcs.
    nx.draw_networkx_edges(
        G,
        pos,
        ax=ax,
        arrows=True,
        node_size=160,
        edge_color="#B8B8B8",
        width=0.7,
        arrowsize=7,
        alpha=0.35,
        connectionstyle="arc3,rad=0.05"
    )

    # Highlight the shortest path.
    if active_edges:

        nx.draw_networkx_edges(
            G,
            pos,
            ax=ax,
            edgelist=active_edges,
            arrows=True,
            node_size=220,
            edge_color="#225EA8",
            width=3.0,
            arrowsize=14,
            connectionstyle="arc3,rad=0.05"
        )

    # Overlay interdicted arcs using a narrower dashed line.
    # An interdicted arc can remain on the shortest path
    # because interdiction increases cost rather than
    # removing the arc.
    if attack_edges:

        nx.draw_networkx_edges(
            G,
            pos,
            ax=ax,
            edgelist=attack_edges,
            arrows=True,
            node_size=220,
            edge_color="#D73027",
            width=2.0,
            arrowsize=12,
            style="dashed",
            connectionstyle="arc3,rad=0.05"
        )

    # Draw background nodes with minimal visual emphasis.
    nx.draw_networkx_nodes(
        G,
        pos,
        ax=ax,
        nodelist=background_nodes,
        node_size=45,
        node_color="#EEEEEE",
        edgecolors="#AAAAAA",
        linewidths=0.5
    )

    # Assign colors to relevant nodes.
    colors = [
        "#DCEFE3" if u == s
        else "#F5E2D0" if u == t
        else "white"
        for u in highlighted_nodes
    ]

    # Draw nodes involved in the solution.
    nx.draw_networkx_nodes(
        G,
        pos,
        ax=ax,
        nodelist=highlighted_nodes,
        node_size=220,
        node_color=colors,
        edgecolors="#333333",
        linewidths=0.9
    )

    # Label only nodes involved in the displayed solution.
    labels = {
        u: "s" if u == s
        else "t" if u == t
        else str(u)
        for u in highlighted_nodes
    }

    nx.draw_networkx_labels(
        G,
        pos,
        labels=labels,
        ax=ax,
        font_size=10
    )

    # Determine the full extent of the Graphviz layout.
    x_coords = [p[0] for p in pos.values()]
    y_coords = [p[1] for p in pos.values()]

    x_min, x_max = min(x_coords), max(x_coords)
    y_min, y_max = min(y_coords), max(y_coords)

    # Scale padding to the actual coordinate range.
    x_pad = max(0.08 * (x_max - x_min), 1.0)
    y_pad = max(0.12 * (y_max - y_min), 1.0)

    # Explicitly set identical limits for every panel.
    ax.set_xlim(x_min - x_pad, x_max + x_pad)
    ax.set_ylim(y_min - y_pad, y_max + y_pad)

    ax.set_aspect("auto")
    ax.set_axis_off()


def main():

    """Generate a four-panel shortest-path interdiction comparison."""

    # COMMAND LINE ARGUMENTS

    # read command line arguments
    parser = argparse.ArgumentParser(
        description="Visualize shortest-path interdiction for one fixed evaluation graph.")

    # make the model positional argument optional so the supplied
    # default is actually used when the argument is omitted
    parser.add_argument("model_type",nargs="?",type=str,
        choices=["tropical", "transformer", "gnn", "edge_transformer","tropical_v2"],
        default="tropical_v2")

    # make the problem positional argument optional for the same reason
    parser.add_argument("problem_type",nargs="?",type=str,
        choices=["shortest_path"],
        default="shortest_path")

    # evaluation mode determines which pre-generated graph collection is loaded:
    # in-distribution, out-of-distribution size, Wood benchmark, or external network
    parser.add_argument("--eval_mode",nargs="?", type=str,
        choices=["id_new", "value_ood", "ood_size", "wood", "wood_exp", "external"],
        default="id_new",)

    # optional experiment tag identifies a retrained model checkpoint without
    # overwriting or confusing it with results from an earlier training run
    parser.add_argument("--experiment_tag",nargs="?", type=str,default=None,)

    # number of graph nodes
    parser.add_argument("--n",type=int,default=30)

    # number of directed graph edges
    parser.add_argument("--m",type=int,default=75)

    # number of edges that may be interdicted
    parser.add_argument("--k",type=int,default=1)

    # replication number used to reproduce a specific test graph
    parser.add_argument("--rep",type=int,default=0)

    parser.add_argument("--candidate_pool_extra", type=int, default=4)
    parser.add_argument("--checkpoint", default=None,
                        help="Explicit checkpoint path (overrides experiment tag).")
    parser.add_argument("--graph_file", default=None,
                        help="Override evaluation pickle path.")
    parser.add_argument("--graph_index", type=int, default=None,
                        help="Select an exact zero-based entry in the evaluation pickle.")
    parser.add_argument("--evaluation_tag", default=None,
                        help="Use eval_filtered for filtered synthetic graphs.")
    parser.add_argument("--normmax", choices=["auto", "0", "1"], default="auto",
                        help="Override normalization only when needed to match evaluation.")
    args = parser.parse_args()
    if args.candidate_pool_extra < 0:
        parser.error("--candidate_pool_extra must be nonnegative")

    # store command-line arguments under concise local names
    model_type = args.model_type
    problem_type = args.problem_type
    n = args.n
    m = args.m
    k = args.k
    rep = args.rep
    eval_mode = args.eval_mode
    experiment_tag = args.experiment_tag
    # Match evaluate.py, including the five-seed experiment suffix convention.
    normalization_tag = experiment_tag
    if args.checkpoint and normalization_tag is None:
        stem = os.path.basename(args.checkpoint)
        prefix = f"{model_type}_{problem_type}"
        if stem == prefix + "_best_model.pt":
            normalization_tag = None
        elif stem.startswith(prefix + "_") and stem.endswith("_best_model.pt"):
            normalization_tag = stem[len(prefix)+1:-len("_best_model.pt")]
        elif args.normmax == "auto":
            parser.error("Custom checkpoint name: supply --experiment_tag or --normmax.")
    base_tag = normalization_tag
    if base_tag and base_tag.endswith(("_v2", "_v3", "_v4", "_v5")):
        base_tag = base_tag.rsplit("_v", 1)[0]
    normmax = "1" if base_tag in ("mixed_filtered_normmax", "external_only") else "0"
    os.environ["SPIP_NORMMAX"] = normmax if args.normmax == "auto" else args.normmax
    print(f"SPIP_NORMMAX={os.environ['SPIP_NORMMAX']}")

    # validate basic graph and attack settings before generating data
    if n < 2:
        raise ValueError("The graph must contain at least two nodes.")

    if m < 1:
        raise ValueError("The graph must contain at least one edge.")

    if k < 1:
        raise ValueError("The interdiction budget must be positive, as in evaluate.py.")

    # use CUDA when available; otherwise use the CPU
    device = ("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Using device: {device}")
    print(f"Model type: {model_type}")
    print(f"Problem type: {problem_type}")
    print(f"Graph setting: n={n}, m={m}, K={k}, rep={rep}")
    print(f"Evaluation mode: {eval_mode}")
    print(f"Experiment tag: {experiment_tag}")



    # REPRODUCE ONE EVALUATION GRAPH

    # LOAD FIXED EVALUATION GRAPH

    # construct the path to the fixed evaluation graph collection corresponding
    # to the selected problem type and evaluation mode
    filtered = args.evaluation_tag == "eval_filtered"
    if filtered and eval_mode not in ("id_new", "value_ood", "ood_size"):
        parser.error("Filtered evaluation is only defined for synthetic graphs.")
    suffix = "_filtered_graphs.pkl" if filtered else "_graphs.pkl"
    graph_path = args.graph_file or f"evaluation_graphs/{problem_type}_{eval_mode}{suffix}"

    # load the exact graph instances previously generated for evaluation so the
    # visualization uses the same networks as the quantitative evaluation pipeline
    with open(graph_path, "rb") as f:
        evaluation_graphs = pickle.load(f)

    if args.graph_index is not None:
        if not 0 <= args.graph_index < len(evaluation_graphs):
            raise ValueError("Graph index out of range.")
        graph_data = evaluation_graphs[args.graph_index]
        if eval_mode in ("wood", "wood_exp"):
            k = graph_data["attack_budget"]
    elif eval_mode in ("id_new", "value_ood", "ood_size"):

        # locate the single pre-generated synthetic graph matching the requested
        # node count, edge count, and replication number
        matching_graphs = [graph_data for graph_data in evaluation_graphs
                           if graph_data["n"] == n and graph_data["m"] == m
                           and graph_data["rep"] == rep]

        # fail explicitly if the requested evaluation instance is not present
        if not matching_graphs:
            raise ValueError(f"No evaluation graph found for "
                f"n={n}, m={m}, rep={rep}.")

        if len(matching_graphs) != 1:
            raise ValueError("Ambiguous graph selection; use --graph_index.")
        graph_data = matching_graphs[0]



    elif eval_mode in ("wood", "wood_exp"):

        # for Wood evaluation, the --rep argument is reused as the Wood benchmark
        # problem number rather than as a synthetic graph replication index
        matching_graphs = [graph_data for graph_data in evaluation_graphs
                           if graph_data["wood_problem"] == rep]

        if not matching_graphs:
            raise ValueError(f"No Wood problem {rep} found.")

        if len(matching_graphs) != 1:
            raise ValueError("Ambiguous graph selection; use --graph_index.")
        graph_data = matching_graphs[0]

        # Wood benchmark instances specify their own interdiction budget, so replace
        # the command-line K value with the budget stored for the selected problem
        k = graph_data["attack_budget"]



    elif eval_mode == "external":

        # External evaluation now contains multiple OD instances. Require an
        # explicit graph index whenever the file contains more than one instance.
        if len(evaluation_graphs) != 1:
            raise ValueError("Multiple external instances: select one with --graph_index.")

        graph_data = evaluation_graphs[0]

    # retrieve graph information shared by every evaluation mode
    G = graph_data["G"]
    s = graph_data["s"]
    t = graph_data["t"]
    density = graph_data["density"]

    n = graph_data["n"]
    m = graph_data["m"]

    # retrieve optional metadata that exists only for particular evaluation modes
    seed = graph_data.get("seed", None)
    wood_problem = graph_data.get("wood_problem", None)
    network_name = graph_data.get("network_name", None)


    # the interdiction budget cannot exceed the number of generated directed edges
    if k > G.number_of_edges():
        raise ValueError(f"Attack limit K={k} exceeds the graph's "
            f"{G.number_of_edges()} edges.")


    # The shared MIP interface accepts a flow-demand argument, although
    # shortest-path interdiction does not use it.
    flow_demand = 1

    # solve exact interdiction MIP
    sample = solve_instance(G=G,s=s,t=t,density=density,attack_limit=k,problem_type=problem_type,
                            flow_demand=flow_demand)

    # solve_instance returns None when it cannot produce a valid optimal
    # training-style sample
    if sample is None:
        raise RuntimeError("MIP solve failed for this example.")
    
    # ensure downstream helper functions can determine how interdiction changes the graph
    sample["problem_type"] = problem_type
    k = int(sample["attack_limit"])

   

   # LOAD THE TRAINED MODEL CHECKPOINT

    # construct the same architecture used during training
    model = get_model(model_type, problem_type, device)

    # reproduce the checkpoint naming convention from train.py
    # include the optional experiment tag in the results filename so retrained-model
    # evaluations are saved separately rather than overwriting previous results
    if experiment_tag:
        run_name = (f"{model_type}_{problem_type}_{experiment_tag}")
    else:
        run_name = f"{model_type}_{problem_type}"

    # use the checkpoint with the lowest validation loss
    checkpoint_path = args.checkpoint or (f"saved_models/{run_name}_best_model.pt")

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Could not find model checkpoint: {checkpoint_path}")

    # load the complete checkpoint dictionary so the model state dict can be extracted
    checkpoint = torch.load(checkpoint_path,map_location=device,weights_only=False)

    # copy the saved learned parameters into the model architecture
    model.load_state_dict(checkpoint["model_state_dict"])

    # disable dropout and other training-specific behavior
    model.eval()



    # CONVERT GRAPH TO MODEL INPUT TENSORS

    # sample_to_tensors returns edge features, graph-structure bias,
    # MIP attack labels, and attack limit
    edge_features, edge_bias, _, _ = sample_to_tensors(sample)

    # add a batch dimension and move edge features to the selected
    # device using the same dtype used during training
    edge_features = (edge_features.unsqueeze(0).to(device))

    # add a batch dimension to the pairwise edge-bias matrix
    edge_bias = (edge_bias.unsqueeze(0).to(device))

    # this batch contains one graph and therefore requires no padding
    # mark every edge position as valid
    mask = torch.ones(1,edge_features.shape[1],dtype=torch.bool,device=device)



    # GENERATE MODEL-PREDICTED INTERDICTION

    # disable gradient tracking because visualization requires only a forward prediction
    with torch.no_grad():
        logits = model(edge_features, edge_bias=edge_bias, mask=mask)

    # remove the batch dimension to obtain one score per graph edge
    real_logits = logits[0]

    # confirm that the budget is valid for the model's edge sequence
    num_edges = real_logits.numel()

    if not 0 <= k <= num_edges:
        raise ValueError(f"Invalid attack limit K={k} for a graph "
            f"with {num_edges} edges.")

    # identify which arcs are eligible for interdiction; Wood source/sink connection arcs 
    # are marked noninterdictable, while ordinary synthetic/external arcs are generally eligible
    interdictable_mask = torch.tensor(sample["interdictable"],dtype=torch.bool,device=device,)

    # count the number of arcs available to the model for selection
    num_interdictable = int(interdictable_mask.sum().item())

    # ensure the requested interdiction budget can be satisfied using eligible arcs
    if k > num_interdictable:
        raise ValueError(f"Attack limit K={k} exceeds the number "
            f"of interdictable arcs ({num_interdictable}).")

    # GENERATE DIRECT TOP-K PREDICTION

    # Reproduce the evaluator's separate top-K prediction and pool ranking.
    masked_logits = real_logits.clone()
    masked_logits[~interdictable_mask] = float("-inf")
    if not torch.isfinite(real_logits[interdictable_mask]).all():
        raise ValueError("Nonfinite eligible model scores.")
    predicted_attack = torch.zeros_like(real_logits)
    if k > 0:
        predicted_attack[torch.topk(masked_logits, k=k).indices] = 1.0
    predicted_attack_list = predicted_attack.cpu().int().tolist()
    # LEARNING-GUIDED CANDIDATE SEARCH

    # Reuse the exact evaluation routine instead of duplicating its search.
    candidate_attack_list, search_objective, pool_size, num_candidates = candidate_search(
        sample=sample, masked_logits=masked_logits,
        interdictable_mask=interdictable_mask, k=k,
        problem_type=problem_type, candidate_pool_extra=args.candidate_pool_extra)
    ranked_indices = torch.topk(masked_logits, k=pool_size).indices.cpu().tolist()
    direct_indices = {i for i, a in enumerate(predicted_attack_list) if a}
    if not direct_indices.issubset(ranked_indices):
        print("WARNING: tied scores caused direct top-K to differ from candidate pool membership.")
    optimal_attack_list = sample["attack"]
    no_attack = [0] * num_edges

    # Validate edge alignment, eligibility and budget for every solution.
    if len(set(zip(sample["u"], sample["v"]))) != num_edges:
        raise ValueError("Parallel arcs cannot be represented by nx.DiGraph.")
    for attack in (no_attack, predicted_attack_list, candidate_attack_list,
                   optimal_attack_list):
        validate_attack_list(sample, attack)
        if sum(attack) > k or any(a and not eligible for a, eligible in
                                  zip(attack, sample["interdictable"])):
            raise ValueError("Infeasible interdiction vector.")

    # RECONSTRUCT ALL FOUR GRAPH STATES AND SOLVE FOLLOWER PROBLEMS

    attacks = [no_attack, predicted_attack_list, candidate_attack_list,
               optimal_attack_list]
    graphs = [graph_from_sample(sample, attack) for attack in attacks]
    solutions = [solve_follower_for_visualization(graph, s, t, problem_type)
                 for graph in graphs]
    objectives = [sol["objective"] for sol in solutions]
    z_original, z_direct, z_candidate, z_optimal = objectives
    tol = 1e-6
    import math
    evaluator_objectives = [evaluate_attack_objective(sample, attack, problem_type)
                            for attack in attacks]
    stored_optimal = float(sample["path_length"])
    for plotted, evaluated in zip(objectives, evaluator_objectives):
        if not math.isclose(plotted, evaluated, rel_tol=0, abs_tol=tol):
            raise RuntimeError("Plotted and evaluation follower objectives disagree.")
    if abs(search_objective - z_candidate) > tol:
        raise RuntimeError("Candidate objective mismatch.")
    if abs(stored_optimal - z_optimal) > tol:
        raise RuntimeError("Stored MIP path_length and recomputed objective disagree.")
    if not all(math.isfinite(z) for z in objectives) or stored_optimal <= 0:
        raise RuntimeError("Expected finite objectives and positive MIP objective.")
    if any(z < z_original - tol or z > stored_optimal + tol for z in objectives):
        raise RuntimeError(f"Unexpected objective bounds: {objectives}")
    if z_candidate < z_direct - tol:
        raise RuntimeError("Candidate search worsened direct prediction; check tied rankings.")
    gaps = [100 * (stored_optimal - z) / max(abs(stored_optimal), 1e-8)
            for z in objectives]

    # DRAW THE FOUR-PANEL COMPARISON FIGURE

    # Shared node positions and axes limits across all four panels.
    # Generate a hierarchical layout for the directed network.
    # Arrange nodes primarily from left to right to improve
    # the visibility of source-to-sink paths and reduce crossings.

    layout_G = G.copy()

    layout_G.graph["graph"] = {"rankdir": "LR", "nodesep": "0.45", "ranksep": "0.85", "splines": "true"}

    # Use the same node positions across all four panels so that
    # differences reflect interdiction decisions rather than
    # changes in the network layout.

    pos = nx.nx_pydot.graphviz_layout(layout_G, prog="dot")
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    # Identify the network dimensions and interdiction budget
    # shared across all four solution panels.
    fig.suptitle(
        "Shortest-Path Interdiction Example",
        fontsize=20,
        fontweight="bold",
        y=0.98
    )

    fig.text(
        0.5, 0.935,
        f"{n} Nodes, {m} Arcs | "
        f"Interdiction Budget: $K={k}$ | "
        f"Candidate Pool: {pool_size} Arcs",
        ha="center",
        fontsize=15
    )
    names = ["(a) Original network", "(b) Direct prediction",
             "(c) Candidate search", "(d) Exact MIP"]
    for i, ax in enumerate(axes.flat):
        title = f"{names[i]}\nObjective: {objectives[i]:.2f}"
        if i:
            title += f" | Gap: {gaps[i]:.1f}%"
        draw_panel(ax, graphs[i], pos, title, solutions[i]["active_edges"],
                   get_attack_edges(sample, attacks[i]), s, t)


    legend = [Line2D([0], [0], color="#B8B8B8", lw=1, label="Network arc"),
              Line2D([0], [0], color="#225EA8", lw=3, label="Shortest path"),
              Line2D([0], [0], color="#D73027", lw=1.8, ls="--",
                     label="Interdicted arc")]
    fig.legend(handles=legend, loc="lower center", ncol=3, frameon=False,
               fontsize=12)
    fig.subplots_adjust(left=0.025, right=0.975, top=0.86, bottom=0.08, wspace=0.08, hspace=0.15)


    # SAVE PUBLICATION FIGURES
    output_dir = "results/figures/journal"
    os.makedirs(output_dir, exist_ok=True)
    checkpoint_tag = os.path.splitext(os.path.basename(checkpoint_path))[0]
    instance_tag = f"idx{args.graph_index}" if args.graph_index is not None else f"rep{rep}"
    output_name = (f"spip_{checkpoint_tag}_{eval_mode}_n{n}_m{m}_k{k}_"
                   f"{instance_tag}_extra{args.candidate_pool_extra}_"
                   f"{args.evaluation_tag or 'standard'}_norm{os.environ['SPIP_NORMMAX']}")
    output_path = os.path.join(output_dir, output_name)
    fig.savefig(output_path + ".pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(output_path + ".png", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # PRINT NUMERICAL SUMMARY

    print(f"\nCheckpoint: {checkpoint_path}")
    print(f"Evaluation file: {graph_path}; seed: {seed}; s={s}; t={t}; K={k}")
    print(f"Candidate pool: {pool_size}; combinations: {num_candidates}")
    print(f"Candidate arcs: {[ (sample['u'][i], sample['v'][i]) for i in ranked_indices ]}")
    for name, attack, solution, gap in zip(names, attacks, solutions, gaps):
        print(f"\n{name}: objective={solution['objective']}, gap={gap:.4f}%")
        print(f"Interdicted arcs: {get_attack_edges(sample, attack)}")
        print(f"Shortest path: {solution['path_nodes']}")
    print(f"\nSaved: {output_path}.pdf and .png")

        # DIAGNOSTIC: MARGINAL CONTRIBUTION OF MIP INTERDICTIONS

    print("\nMARGINAL CONTRIBUTION OF MIP INTERDICTIONS")

    full_objective = evaluate_attack_objective(
        sample,
        optimal_attack_list,
        problem_type
    )

    edge_list = list(zip(sample["u"], sample["v"]))

    for idx, attacked in enumerate(optimal_attack_list):

        if attacked != 1:
            continue

        # Remove one interdiction while retaining all others.
        reduced_attack = list(optimal_attack_list)
        reduced_attack[idx] = 0

        reduced_objective = evaluate_attack_objective(
            sample,
            reduced_attack,
            problem_type
        )

        contribution = full_objective - reduced_objective

        print(
            f"Removing interdiction {edge_list[idx]}: "
            f"Objective = {reduced_objective:.2f}, "
            f"Marginal contribution = {contribution:.2f}"
        )


if __name__ == "__main__":
    main()
