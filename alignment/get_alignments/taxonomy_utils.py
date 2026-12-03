def get_context_recursive(taxonomy, concept_code, parent_label=None):
    for code, node in taxonomy.items():
        children = node.get("children", {})
        if concept_code in children:
            parent_label = node["label"]
            sibling_labels = [
                child["label"] for cid, child in children.items() if cid != concept_code
            ]
            children_labels = [
                child["label"]
                for child in children[concept_code].get("children", {}).values()
            ]
            return parent_label, children_labels, sibling_labels
        result = get_context_recursive(children, concept_code, node.get("label"))
        if result != (None, [], []):
            return result
    return None, [], []

def get_context_recursive_with_parent(taxonomy, concept_code, parent_label=None, parent_code=None):
    for code, node in taxonomy.items():
        children = node.get("children", {})
        if concept_code in children:
            current_parent_label = node["label"]
            current_parent_code = code
            sibling_labels = [
                child["label"] for cid, child in children.items() if cid != concept_code
            ]
            children_labels = [
                child["label"]
                for child in children[concept_code].get("children", {}).values()
            ]
            return current_parent_label, current_parent_code, children_labels, sibling_labels

        result = get_context_recursive_with_parent(
            children, concept_code, node.get("label"), code
        )
        if result != (None, None, [], []):
            return result

    return None, None, [], []


def is_leaf_node(taxonomy, concept_code):
    for parent_code, parent_data in taxonomy.items():
        if "children" in parent_data and concept_code in parent_data["children"]:
            return not parent_data["children"][concept_code].get("children")
    return True


def get_root_ancestor_code(taxonomy, concept_code):
    def find_parent(code):
        for parent_code, parent_data in taxonomy.items():
            if "children" in parent_data and code in parent_data["children"]:
                return parent_code
        return None

    current = concept_code
    while True:
        parent = find_parent(current)
        if not parent:
            return current
        current = parent


def get_level(taxonomy, concept_code):
    def find_parent_recursive(taxonomy, target_code):
        for code, data in taxonomy.items():
            if "children" in data and target_code in data["children"]:
                return code
            if "children" in data:
                result = find_parent_recursive(data["children"], target_code)
                if result:
                    return result
        return None

    level = 0
    current = concept_code
    while True:
        parent = find_parent_recursive(taxonomy, current)
        if not parent:
            break
        level += 1
        current = parent
    return level


def find_node_by_code(taxonomy, target_code):
    for code, node in taxonomy.items():
        if code == target_code:
            return node
        if "children" in node:
            result = find_node_by_code(node["children"], target_code)
            if result:
                return result
    return None

def get_parent_code(taxonomy, child_code):
    for code, node in taxonomy.items():
        if child_code in node.get("children", {}):
            return code
        for subcode, subnode in node.get("children", {}).items():
            if child_code in subnode.get("children", {}):
                return subcode
            for subsubcode in subnode.get("children", {}).keys():
                if child_code in subnode["children"].get(subsubcode, {}).get("children", {}):
                    return subsubcode
    return None

def get_children_codes(taxonomy, parent_code):
    node = find_node_by_code(taxonomy, parent_code)
    if node:
        return list(node.get("children", {}).keys())
    return []
