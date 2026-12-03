PROMPT_TEMPLATES = {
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
}
