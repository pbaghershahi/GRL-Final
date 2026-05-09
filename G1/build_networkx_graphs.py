#!/usr/bin/env python3
"""Build NetworkX graphs from the local graph parquet datasets.

The training/validation parquet files contain graph structure in text columns
(`nodes`, `edges`, `direction`). This script parses those columns and stores
NetworkX graph objects under `data/` without loading a model or starting RL.
"""

from __future__ import annotations

import argparse
import ast
import pickle
from pathlib import Path
from typing import Any, Iterable

import networkx as nx
import pandas as pd


DEFAULT_TRAIN = "data/train.parquet"
DEFAULT_VAL = "data/test.parquet"
DEFAULT_OUTPUT_DIR = "data/networkx_graphs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert graph parquet rows into NetworkX graphs.")
    parser.add_argument("--train", default=DEFAULT_TRAIN, help="Path to training parquet file.")
    parser.add_argument("--val", default=DEFAULT_VAL, help="Path to validation/test parquet file.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Directory to store graph pickles/manifests.")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val"],
        choices=["train", "val"],
        help="Which splits to convert.",
    )
    parser.add_argument(
        "--node-source",
        default="union",
        choices=["union", "edges", "declared"],
        help=(
            "How to choose graph nodes: edge endpoint IDs only, declared nodes column only, "
            "or union of both. Union keeps isolated nodes when the nodes column declares them."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum rows per split, useful for quick checks.",
    )
    parser.add_argument(
        "--individual-files",
        action="store_true",
        help="Also write one pickle per graph under output-dir/<split>/graphs/.",
    )
    return parser.parse_args()


def parse_literal(value: Any, column_name: str) -> Any:
    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    if isinstance(value, str):
        text = value.strip()
        if text.lower() in {"", "none", "nan"}:
            return None
        try:
            return ast.literal_eval(text)
        except (SyntaxError, ValueError) as exc:
            raise ValueError(f"Could not parse {column_name} value: {value!r}") from exc
    return value


def normalize_node_id(value: Any) -> Any:
    if hasattr(value, "item"):
        value = value.item()
    return value


def is_edge_record(value: Any) -> bool:
    return (
        isinstance(value, (list, tuple))
        and len(value) >= 2
        and not isinstance(value[0], (list, tuple, dict, set))
        and not isinstance(value[1], (list, tuple, dict, set))
    )


def flatten_nodes(value: Any) -> set[Any]:
    if value is None:
        return set()
    if isinstance(value, (str, bytes)):
        return {value}
    if isinstance(value, Iterable):
        nodes = set()
        for item in value:
            nodes.update(flatten_nodes(item))
        return nodes
    return {normalize_node_id(value)}


def nodes_from_declared(nodes_value: Any) -> set[Any]:
    parsed = parse_literal(nodes_value, "nodes")
    if parsed is None:
        return set()

    if isinstance(parsed, tuple) and len(parsed) == 2 and all(isinstance(v, int) for v in parsed):
        start, end = parsed
        if start <= end:
            return set(range(start, end + 1))

    if isinstance(parsed, Iterable) and not isinstance(parsed, (str, bytes)):
        return flatten_nodes(parsed)

    return {normalize_node_id(parsed)}


def parse_edge_list(edge_values: Any) -> list[tuple[Any, Any, dict[str, Any]]]:
    edges = []
    for edge in edge_values or []:
        if not isinstance(edge, (list, tuple)) or len(edge) < 2:
            raise ValueError(f"Invalid edge record: {edge!r}")

        source = normalize_node_id(edge[0])
        target = normalize_node_id(edge[1])
        attrs: dict[str, Any] = {}
        if len(edge) >= 3:
            # GRPOLambda: weighted graph tasks encode weights as the third tuple item.
            attrs["weight"] = normalize_node_id(edge[2])
        if len(edge) > 3:
            attrs["extra"] = tuple(normalize_node_id(v) for v in edge[3:])
        edges.append((source, target, attrs))
    return edges


def split_declared_nodes(nodes_value: Any, num_graphs: int) -> list[set[Any]]:
    parsed = parse_literal(nodes_value, "nodes")
    if parsed is None:
        return [set() for _ in range(num_graphs)]

    if isinstance(parsed, tuple) and len(parsed) == 2 and all(isinstance(v, int) for v in parsed):
        return [nodes_from_declared(nodes_value)]

    if (
        isinstance(parsed, (list, tuple))
        and len(parsed) == num_graphs
        and all(isinstance(part, Iterable) and not isinstance(part, (str, bytes)) for part in parsed)
    ):
        return [flatten_nodes(part) for part in parsed]

    return [flatten_nodes(parsed)]


def split_edges(edges_value: Any) -> list[list[tuple[Any, Any, dict[str, Any]]]]:
    parsed = parse_literal(edges_value, "edges")
    if parsed is None:
        return [[]]

    if len(parsed) == 0:
        return [[]]

    if all(is_edge_record(edge) for edge in parsed):
        return [parse_edge_list(parsed)]

    if all(isinstance(part, (list, tuple)) for part in parsed):
        return [parse_edge_list(part) for part in parsed]

    raise ValueError(f"Could not determine graph edge structure from: {edges_value!r}")


def build_graph(
    row: pd.Series,
    row_index: int,
    split: str,
    node_source: str,
    graph_index: int,
    parsed_edges: list[tuple[Any, Any, dict[str, Any]]],
    declared_nodes: set[Any],
) -> nx.Graph:
    direction = str(row.get("direction", "undirected")).lower()
    graph: nx.Graph = nx.DiGraph() if direction == "directed" else nx.Graph()

    edge_nodes = {node for source, target, _ in parsed_edges for node in (source, target)}

    if node_source == "edges":
        nodes = edge_nodes
    elif node_source == "declared":
        nodes = declared_nodes
    else:
        nodes = edge_nodes | declared_nodes

    graph.add_nodes_from(sorted(nodes))
    for source, target, attrs in parsed_edges:
        graph.add_edge(source, target, **attrs)

    graph.graph.update(
        {
            "split": split,
            "row_index": int(row_index),
            "graph_index": int(graph_index),
            "task": row.get("task"),
            "answer": row.get("answer"),
            "answer_type": row.get("answer_type"),
            "direction": row.get("direction"),
            "source_file": row.get("source_file"),
            "samples": row.get("samples"),
            "node_source": node_source,
        }
    )
    return graph


def graphs_for_row(row: pd.Series, row_index: int, split: str, node_source: str) -> list[nx.Graph]:
    edge_components = split_edges(row.get("edges"))
    node_components = split_declared_nodes(row.get("nodes"), num_graphs=len(edge_components))
    if len(node_components) == 1 and len(edge_components) > 1:
        node_components = node_components * len(edge_components)

    graphs = []
    for graph_index, parsed_edges in enumerate(edge_components):
        declared_nodes = node_components[graph_index] if graph_index < len(node_components) else set()
        graphs.append(
            build_graph(
                row=row,
                row_index=row_index,
                split=split,
                node_source=node_source,
                graph_index=graph_index,
                parsed_edges=parsed_edges,
                declared_nodes=declared_nodes,
            )
        )
    return graphs


def write_pickle(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)


def convert_split(split: str, parquet_path: str, output_dir: Path, node_source: str, limit: int | None, individual: bool):
    df = pd.read_parquet(parquet_path)
    if limit is not None:
        df = df.head(limit)

    split_dir = output_dir / split
    graph_records = []
    manifest_rows = []

    individual_dir = split_dir / "graphs"
    if individual:
        individual_dir.mkdir(parents=True, exist_ok=True)

    for row_index, row in df.iterrows():
        graphs = graphs_for_row(row=row, row_index=int(row_index), split=split, node_source=node_source)
        graph_records.append(
            {
                "row_index": int(row_index),
                "task": row.get("task"),
                "answer": row.get("answer"),
                "answer_type": row.get("answer_type"),
                "direction": row.get("direction"),
                "graphs": graphs,
            }
        )

        graph_file = None
        if individual:
            graph_file = individual_dir / f"{int(row_index):06d}.pkl"
            write_pickle(graph_file, graphs)

        manifest_rows.append(
            {
                "row_index": int(row_index),
                "task": row.get("task"),
                "answer": row.get("answer"),
                "answer_type": row.get("answer_type"),
                "direction": row.get("direction"),
                "num_graphs": len(graphs),
                "num_nodes": ";".join(str(graph.number_of_nodes()) for graph in graphs),
                "num_edges": ";".join(str(graph.number_of_edges()) for graph in graphs),
                "is_directed": ";".join(str(graph.is_directed()) for graph in graphs),
                "graph_file": str(graph_file) if graph_file is not None else "",
            }
        )

    write_pickle(split_dir / f"{split}_graph_records.pkl", graph_records)
    manifest = pd.DataFrame(manifest_rows)
    split_dir.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(split_dir / f"{split}_manifest.csv", index=False)
    return len(graph_records), split_dir / f"{split}_graph_records.pkl", split_dir / f"{split}_manifest.csv"


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)

    split_paths = {
        "train": args.train,
        "val": args.val,
    }

    for split in args.splits:
        count, graph_path, manifest_path = convert_split(
            split=split,
            parquet_path=split_paths[split],
            output_dir=output_dir,
            node_source=args.node_source,
            limit=args.limit,
            individual=args.individual_files,
        )
        print(f"{split}: wrote {count} graphs to {graph_path}")
        print(f"{split}: wrote manifest to {manifest_path}")


if __name__ == "__main__":
    main()
