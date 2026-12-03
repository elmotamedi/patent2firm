PROMPT_TEMPLATES = {
    "alignment_decision":"""
    You are an expert in ontology and taxonomy alignment. Your task is to determine the semantic alignment type between two concepts: one from the **source taxonomy** and one from the **target taxonomy**.

    There are three possible alignment types:

    - **1 = equivalent**: The source and target concepts refer to the same or highly similar real-world concept.
    - **2 = is_sub**: The source concept is a more specific type (i.e., subclass or narrower concept) of the target concept.
    - **3 = other**: No direct alignment exists. Use this when the relationship doesn't fit the definitions of 'equivalent' or 'is_sub'.

    Each concept is provided with:
    - Its label (main concept name).
    - Its parent's label (optional).
    - A list of children labels (optional).

    You must consider:
    - The semantics of the concept labels.
    - Their hierarchical context (parent and children).
    - Your own background knowledge in domain-specific taxonomy relationships.

    ---

    ### Output Instruction:
    Respond with exactly one of the following **numbers**:  
    **`1`** (equivalent), **`2`** (is_sub), or **`3`** (other)  
    Do not provide explanations or extra text.

    ---

    ### Input:

    **Source Taxonomy**  
    - Parent: {source_parent_label}  
    - Concept: {source_concept_label}  
    - Children: {source_children_labels}  

    **Target Taxonomy**  
    - Parent: {target_parent_label}  
    - Concept: {target_concept_label}  
    - Children: {target_children_labels}  
    """,
    "alignment_decision_v2":"""
    You are an expert in ontology and taxonomy alignment. Your task is to determine the semantic alignment type between two concepts: one from the **source taxonomy** and one from the **target taxonomy**.

    There are three possible alignment types:

    - **1 = equivalent**: The source and target concepts refer to the same real-world concept with the same scope.
    - **2 = is_sub**: The source concept is a narrower, more specific type of the target concept.
    - **3 = is_sup**: The source concept is a broader, more general type than the target concept.
    - **4 = other**: Use this when the concepts are related or share terms but do not have a clear equivalence or subsumption relation.

    ### Guidelines:
    - Focus on the **semantic meaning, function, and scope** of the concepts.
    - Do **not rely on label length** or number of terms — longer labels are not necessarily more general.
    - If the concepts **partially overlap** but one does not clearly subsume the other, choose **4 = other**.
    - Use the provided **descriptions and parent context** to guide your decision.

    Each concept is provided with:
    - Its label (main concept name).
    - Its parent's label (optional).
    - A list of children labels (optional).
    - A list of sibling labels (optional)

    You must consider:
    - The semantics of the concept labels.
    - Their hierarchical context (parent and children).
    - Your own background knowledge in domain-specific taxonomy relationships.

    ---

    ### Output Instruction:
    Respond with exactly one number:  
    **`1`** (equivalent), **`2`** (is_sub), **`3`** (is_sup), or **`4`** (other)  
    Do **not** provide explanations or extra text.

    ---

    ### Input:

    **Source Taxonomy**  
    - Parent: {source_parent_label}  
    - Concept: {source_concept_label}  
    - Children: {source_children_labels}

    **Target Taxonomy**  
    - Parent: {target_parent_label}  
    - Concept: {target_concept_label}  
    - Children: {target_children_labels}  
    """,

    "alignment_decision_v4":"""
    You are an expert in ontology and taxonomy alignment. Your task is to determine the alignment type between a source concept from an innovation taxonomy (e.g., CPC) and a target concept from an industrial taxonomy (e.g., SIC).
    There are three alignment types you must choose from: 
    1 = equivalent: The source and target refer to the same real-world concept with similar scope and function. 
    2 = is_sub: The source concept is a more specific, narrower, or technical part of the target concept (i.e., it is a subtype or a component of it). 
    3 = other: Use this when the source and target are related in some other way or have weak/no clear hierarchical relation.

    ### Guidelines:
    - Focus on the **functional scope, meaning, and application domain** of the two concepts.
    - Even if the source has a detailed or technical description, it may still be is_sub if it contributes to or supports the broader concept.
    - Do not assign "equivalent" if the source concept includes extra components that the target does not. In such cases, prefer "is_sup".
    - Always ensure logical consistency: if the parent of a source concept is already aligned to the target as equivalent or is_sub, then the child source concept can only be aligned as is_sub or other. A child cannot be is_sup or equivalent if its parent is already narrower or equal in scope.

   ### Output Instruction:
    Respond with exactly one number:  
    **`1`** (equivalent), **`2`** (is_sub), **`3`** (other)
    Do **not** provide explanations or extra text.

    ### Input:

    **Source Concept**  
    - Label: {source_concept_label}  

    **Target Concept**  
    - Label: {target_concept_label}  
    ** Alignment Reasoning**
    - alignment reasoning: {alignment_reasoning}
    """,

    "alignment_decision_v5":"""
    You are an expert in ontology and taxonomy alignment. Your task is to analyze two concepts —one from an innovation taxonomy (e.g., CPC) and one from an industrial taxonomy (e.g., SIC)— and determine the most appropriate semantic alignment between them.
    There are four possible alignment types you must choose from:

    1 = equivalent  
    → The source and target refer to the same real-world concept with similar scope, function, and application.

    2 = is_sub  
    → The source concept is a more specific, narrower, or more technical component of the target concept. It should fit entirely **within** the functional and domain scope of the target.

    3 = is_sup  
    → The source concept is a broader or more general concept than the target. It includes the target as one of its components or subtypes.

    4 = other  
    → Use this when:
    - The source only **partially overlaps** with the target (e.g., it adds unrelated domains).
    - The concepts are **related but not hierarchically**.
    - You are **unsure** about any clear alignment type above.

    ---

    ### Guidelines:
    - Focus on the **functional scope, meaning, and application domain** of the two concepts.
    - Even if the source has a detailed or technical description, it may still be is_sub if it contributes to or part of the broader concept.
    - Do not assign "equivalent" if the source concept includes extra components that the target does not. In such cases, prefer "is_sup".
    - Always ensure logical consistency: if the parent of a source concept is already aligned to the target as equivalent or is_sub, then the child source concept can only be aligned as is_sub or other. A child cannot be is_sup or equivalent if its parent is already narrower or equal in scope.

   ### Output Instruction:
    Respond with exactly one number:  
    **`1`** (equivalent), **`2`** (is_sub), **`3`** (is_sup), **`4`** (other)
    Do **not** provide explanations or extra text.

    ### Input:

    **Source Concept**  
    - Label: {source_concept_label}  

    **Target Concept**  
    - Label: {target_concept_label}  
    ** Alignment Reasoning**
    - alignment reasoning: {alignment_reasoning}
    """,

    "alignment_reasoning_v4": """
    You are an expert in ontology and taxonomy alignment. Your task is to determine the alignment type between a source concept from an innovation taxonomy (e.g., CPC) and a target concept from an industrial taxonomy (e.g., SIC).
    There are three alignment types you must choose from: 
    1 = equivalent: The source and target refer to the same real-world concept with similar scope and function. 
    2 = is_sub: The source concept is a more specific, narrower, or technical part of the target concept (i.e., it is a subtype or a component of it). 
    3 = other: Use this when the source and target are related in some other way or have weak/no clear hierarchical relation.
    
    Reasoning Instructions: Think step-by-step through the following: 
    Source Concept: What does it describe? What is its scope, activity, domain, or application?
    Target Concept: What does it describe? What is its general function and domain? 
    Compare: Does one encompass the other? Is one clearly more specific or technical? Are they describing the same real-world process or activity? Choose "other" if the relation is not exactly equivalanet or is sub. So if source is partially covering what the target is covering then you should assign "other".
    Wrap your anlysis in <analysis> </analysis> tag.
    
    ### Input: Source Concept (from CPC) 
    - Parent: {sp_label} ,
    - Label: {s_label} 
    - Description: {sd}
    Target Concept (from SIC) 
    - Parent: {tp_label} 
    - Label: {t_label}
    - Description: {td} 
    """,

    "alignment_reasoning_v5": """
    You are an expert in ontology and taxonomy alignment. Your task is to analyze two concepts — one from an innovation taxonomy (e.g., CPC) and one from an industrial taxonomy (e.g., SIC) — and determine the most appropriate semantic alignment between them.

    There are four possible alignment types:
    1 = equivalent  
    → The source and target refer to the same real-world concept with similar scope, function, and application.

    2 = is_sub  
    → The source concept is a more specific, narrower, or more technical component of the target concept. The source should fit entirely **within** the scope of the target.

    3 = is_sup  
    → The source concept is a broader or more general concept than the target. The source **encompasses** the target as one of its components or subtypes.

    4 = other  
    → Use this when:
    - The source only **partially overlaps** with the target (e.g., adds unrelated domains),
    - The concepts are **related but not hierarchically**,
    - Or you are **unsure** about any clear alignment type above.

    ---

    ### Reasoning Instructions:
    Think step-by-step through the following, and **explicitly answer questions 1–3**:

    1. **Source Concept**: What is its function, scope, domain, or application?
    2. **Target Concept**: What does it describe, and how broad or narrow is it?
    3. **Direct Comparison**:
        - Is the source concept *broader* than the target? Or is it *narrower*? Or are they *equal* in scope?
        - Does the target concept fit entirely within the source, or vice versa?
        - If overlap is only partial or ambiguous, choose **4 = other**.

    **Important:**
    - Do **NOT** confuse "is_sub" with "is_sup".
        - If the source is broader and includes the target, the relation is **is_sup**.
        - If the source is narrower and is a component of the target, the relation is **is_sub**.

    ---

    ### Output:

    Wrap your reasoning in `<analysis>` tags, ending with your explicit decision as:
    `Alignment: [equivalent | is_sub | is_sup | other]`

    ---

    ### Input:

    **Source Concept (from CPC)**
    - Parent: {sp_label}
    - Label: {s_label}
    - Description: {sd}

    **Target Concept (from SIC)**
    - Parent: {tp_label}
    - Label: {t_label}
    - Description: {td}

    ---

    ### Output:
    Write your reasoning inside the tags:

    <analysis>
    [Step-by-step comparison and conclusion]
    </analysis>
    """,

    "create_description_CPC": """
    You are an expert in ontology and taxonomy alignment. Your task is to create a description for a concept from the **CPC taxonomy** (Cooperative Patent Classification), in the context of innovation-related classifications.
    This description will be used for semantic alignment with other taxonomies such as SIC. Keep it concise and focused on the concept’s **core function, scope, and innovation-related content**.

    The concept is:
    < {concept_label}> in the CPC taxonomy.

    Write a short paragraph (1–3 sentences) that clearly explains what this concept is about, including the technologies, methods, or application domains it encompasses.
    """,

    "create_description_SIC": """
    You are an expert in ontology and taxonomy alignment. Your task is to create a description for a concept from the **SIC taxonomy** (Standard Industrial Classification), in the context of innovation-related classifications.
    This description will be used for semantic alignment with other taxonomies such as CPC. Keep it concise and focused on the concept’s **core function, scope, and innovation-related content**.

    The concept is:
    < {concept_label}> in the SIC taxonomy.

    Write a short paragraph (1–3 sentences) that clearly explains what this concept is about, including the technologies, methods, or application domains it encompasses.
    """
    }
