import pickle
import networkx as nx
import json
from tqdm import tqdm

def analyze_graph_records(file_path):
    # Load the pickle file
    with open(file_path, "rb") as f:
        records = pickle.load(f)

    all_results = []

    for record in tqdm(records, desc="Processing Graph Records"):
        record_results = {
            "row_index": record.get("row_index"),
            "task": record["task"],
            "graph_metrics": []
        }

        for i, G in enumerate(record["graphs"]):
            # 1. PageRank
            # Returns a dictionary: {node: pagerank_value}
            pagerank = nx.pagerank(G, alpha=0.85)

            # 2. Clustering Coefficient
            # Returns a dictionary: {node: clustering_value}
            clustering = nx.clustering(G)

            # 3. Normalized Degree
            # Degree centrality is (degree / (n-1)), which is the standard normalization
            degree_norm = nx.degree_centrality(G)

            # Consolidate metrics per node for this specific graph
            node_metrics = {}
            for node in G.nodes():
                node_metrics[node] = {
                    "pagerank": pagerank.get(node, 0),
                    "clustering_coeff": clustering.get(node, 0),
                    "norm_degree": degree_norm.get(node, 0)
                }
            
            record_results["graph_metrics"].append({
                "graph_index": i,
                "metrics": node_metrics
            })
        
        all_results.append(record_results)
    
    return all_results
    

splits = ["train", "val"]

for split in splits:
    path = f"data/networkx_graphs/{split}/{split}_graph_records.pkl"
    output_path_json = f"data/networkx_graphs/{split}/graph_metrics.json"
    
    results = analyze_graph_records(path)

    with open(output_path_json, "w") as f:
        # indent=4 makes the file human-readable
        json.dump(results, f, indent=4)

print(f"Results successfully saved to {output_path_json}")