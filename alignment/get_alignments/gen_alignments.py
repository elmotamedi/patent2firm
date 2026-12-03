import json
import numpy as np
import torch
from sklearn.metrics.pairwise import cosine_similarity

def load_embedding_model(embedding_type, model_name):
    if embedding_type == "bert":
        from transformers import BertTokenizer, BertModel
        tokenizer = BertTokenizer.from_pretrained(model_name)
        model = BertModel.from_pretrained(model_name)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        model.eval()

        def encode(texts):
            embeddings = []
            with torch.no_grad():
                for text in texts:
                    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=128)
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    outputs = model(**inputs)
                    cls_embedding = outputs.last_hidden_state[:, 0, :].squeeze(0)
                    embeddings.append(cls_embedding.cpu().numpy())
            return np.array(embeddings)

    elif embedding_type == "sentence-transformer":
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(model_name)

        def encode(texts):
            return model.encode(texts, convert_to_tensor=False)

    else:
        raise ValueError("Unsupported embedding type.")

    return encode

def build_taxonomy_maps(taxonomy):
    label_map, parent_map, children_map, level_map = {}, {}, {}, {}

    def traverse(node, code, level=0):
        label_map[code] = node["label"]
        level_map[code] = level
        parent = node.get("parent_code")
        if parent:
            parent_map[code] = parent
        if "children" in node and node["children"]:
            children_map[code] = list(node["children"].keys())
            for child_code, child_node in node["children"].items():
                traverse(child_node, child_code, level + 1)
        else:
            children_map[code] = []

    for code, node in taxonomy.items():
        traverse(node, code)

    return label_map, parent_map, children_map, level_map

def compute_enriched_embeddings(labels_map, parent_map, children_map, encode):
    enriched_vectors = {}
    label_texts = list(labels_map.values())
    label_codes = list(labels_map.keys())
    label_embeddings = encode(label_texts)
    label_vec_map = dict(zip(label_codes, label_embeddings))

    for code in label_codes:
        self_vec = label_vec_map[code]
        parent_vec = label_vec_map[parent_map[code]] if code in parent_map else np.zeros_like(self_vec)
        child_codes = children_map.get(code, [])
        avg_child_vec = np.mean([label_vec_map[child] for child in child_codes if child in label_vec_map], axis=0) if child_codes else np.zeros_like(self_vec)
        enriched_vector = np.concatenate([parent_vec, self_vec, avg_child_vec])
        enriched_vectors[code] = enriched_vector

    return enriched_vectors

def compute_embeddings(labels_map, encode):
    label_texts = list(labels_map.values())
    label_codes = list(labels_map.keys())
    label_embeddings = encode(label_texts)
    return dict(zip(label_codes, label_embeddings))


def run_alignment(source_taxonomy, target_taxonomy, encode, sim_threshold=0.5, k=3, output_file="alignment_output.json", use_hierarchy= True):
    print("Building taxonomy maps...")
    source_labels, source_parents, source_children, source_levels = build_taxonomy_maps(source_taxonomy)
    target_labels, target_parents, target_children, target_levels = build_taxonomy_maps(target_taxonomy)

    print("Encoding and enriching...")
    print("Encoding embeddings...")
    if use_hierarchy:
        source_embeddings = compute_enriched_embeddings(source_labels, source_parents, source_children, encode)
        target_embeddings = compute_enriched_embeddings(target_labels, target_parents, target_children, encode)
    else:
        source_embeddings = compute_embeddings(source_labels, encode)
        target_embeddings = compute_embeddings(target_labels, encode)

    source_codes = list(source_embeddings.keys())
    target_codes = list(target_embeddings.keys())
    source_matrix = np.array([source_embeddings[code] for code in source_codes])
    target_matrix = np.array([target_embeddings[code] for code in target_codes])


    source_matrix /= np.linalg.norm(source_matrix, axis=1, keepdims=True)
    target_matrix /= np.linalg.norm(target_matrix, axis=1, keepdims=True)

    sim_matrix = cosine_similarity(target_matrix, source_matrix)
    alignment_results = {}

    print("Computing alignments...")
    for target_idx, target_code in enumerate(target_codes):
        sim_scores = sim_matrix[target_idx]
        top_k_indices = np.argsort(sim_scores)[::-1][:k]
        filtered_matches = [
        {
            "source_code": source_codes[idx],
            "source_label": source_labels[source_codes[idx]],
            "similarity_score": float(sim_scores[idx]),
            "source_level": source_levels[source_codes[idx]]
        }
        for idx in top_k_indices if sim_scores[idx] >= sim_threshold
        ]

        if filtered_matches:
            alignment_results[target_code] = {
                "target_label": target_labels[target_code],
                "target_level": target_levels[target_code],
                "top_matches": filtered_matches
            }

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(alignment_results, f, indent=4)

    print(f"Saved results to {output_file}")
