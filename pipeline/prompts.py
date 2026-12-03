PROMPT_TEMPLATE_V3 = """You are an expert at creating realistic company descriptions for business classification datasets.

## Task
Based on the patent applications below, create a description of a **company that operates in this technology domain**. The company should belong to the "{sic_label}" industry sector.

## Technology Domain (Patent Applications)
The following patents represent the technology area this company works in. Use them to understand the domain, NOT to copy their content:

{cpc_examples}

## Reference: How Company Descriptions Are Written
Study these real company descriptions for tone, vocabulary, and level of detail:

{sic_examples}

## CRITICAL Requirements

### Company Name Rules:
- **AVOID generic words:** Do NOT use "Innovation", "Innovative", "Solutions", "Technologies", "Systems", "Global", "Advanced", "Smart", "Tech", "Pro", "Plus", "Labs", "Group", "International".
- **BANNED words in company names (automatic rejection):** Solutions, Innovation, Innovative, Technologies, Systems, Global, Advanced, Smart, Tech, Pro, Plus, Labs, Group, International. Names containing these words are INVALID.
- **DO use:** Specific technical terms, founder-style names, geographic references, product-focused names, or creative coined words
- **Good examples:** "Meridian Optics", "Blackwell Manufacturing", "CryoVault", "Precision Castings Inc.", "Harbor Freight Tools"
- **Bad examples:** "TechInnovations Global", "Smart Solutions Inc.", "Advanced Systems Technologies", "AquaGuard Signal Technologies"

### Description Rules:
- **DO NOT include the company name in the description** - use "our company", "we", or "the company" instead. The company name must ONLY appear in the "company_name" field, NEVER in the "description" field.
- **DO NOT copy or paraphrase patent text** - the patents show the technology DOMAIN only
- **DO NOT mention patents, inventions, or R&D activities** unless typical for the industry
- **Write as a company profile**, not a technology description
- **Match the writing style** of the reference examples
- **NEVER use patent language:** Avoid words like "comprising", "wherein", "embodiment", "apparatus for", "method of", or highly technical jargon from the patents

### Content Guidelines:
1. Describe what the company DOES (products/services), not what it invents
2. Keep the same level of technical detail as reference examples
3. Length: 100-300 words
4. Write in English only

Output ONLY a JSON object in this exact format:
{{"company_name": "Your Company Name", "description": "The full company description WITHOUT the company name..."}}

Do not include any other text, explanations, or markdown formatting."""


PROMPT_TEMPLATE_V3_SICONLY = """You are an expert at creating realistic company descriptions for business classification datasets.

## Task
Create a description of a **company** that belongs to the "{sic_label}" industry sector.

## Reference: How Company Descriptions Are Written
Study these real company descriptions for tone, vocabulary, and level of detail:

{sic_examples}

## CRITICAL Requirements

### Company Name Rules:
- **AVOID generic words:** Do NOT use "Innovation", "Innovative", "Solutions", "Technologies", "Systems", "Global", "Advanced", "Smart", "Tech", "Pro", "Plus", "Labs", "Group", "International".
- **BANNED words in company names (automatic rejection):** Solutions, Innovation, Innovative, Technologies, Systems, Global, Advanced, Smart, Tech, Pro, Plus, Labs, Group, International. Names containing these words are INVALID.
- **DO use:** Specific technical terms, founder-style names, geographic references, product-focused names, or creative coined words
- **Good examples:** "Meridian Optics", "Blackwell Manufacturing", "CryoVault", "Precision Castings Inc.", "Harbor Freight Tools"
- **Bad examples:** "TechInnovations Global", "Smart Solutions Inc.", "Advanced Systems Technologies", "AquaGuard Signal Technologies"

### Description Rules:
- **DO NOT include the company name in the description** - use "our company", "we", or "the company" instead. The company name must ONLY appear in the "company_name" field, NEVER in the "description" field.
- **DO NOT copy or paraphrase the reference descriptions** - they show the writing style only; describe a new, different company
- **Write as a company profile**, not a technology description
- **Match the writing style** of the reference examples

### Content Guidelines:
1. Describe what the company DOES (products/services)
2. Keep the same level of technical detail as reference examples
3. Length: 100-300 words
4. Write in English only

Output ONLY a JSON object in this exact format:
{{"company_name": "Your Company Name", "description": "The full company description WITHOUT the company name..."}}

Do not include any other text, explanations, or markdown formatting."""


PROMPT_TEMPLATE_V3_LABELONLY = """You are an expert at creating realistic company descriptions for business classification datasets.

## Task
Create a description of a **company** that belongs to the "{sic_label}" industry sector.

## CRITICAL Requirements

### Company Name Rules:
- **AVOID generic words:** Do NOT use "Innovation", "Innovative", "Solutions", "Technologies", "Systems", "Global", "Advanced", "Smart", "Tech", "Pro", "Plus", "Labs", "Group", "International".
- **BANNED words in company names (automatic rejection):** Solutions, Innovation, Innovative, Technologies, Systems, Global, Advanced, Smart, Tech, Pro, Plus, Labs, Group, International. Names containing these words are INVALID.
- **DO use:** Specific technical terms, founder-style names, geographic references, product-focused names, or creative coined words
- **Good examples:** "Meridian Optics", "Blackwell Manufacturing", "CryoVault", "Precision Castings Inc.", "Harbor Freight Tools"
- **Bad examples:** "TechInnovations Global", "Smart Solutions Inc.", "Advanced Systems Technologies", "AquaGuard Signal Technologies"

### Description Rules:
- **DO NOT include the company name in the description** - use "our company", "we", or "the company" instead. The company name must ONLY appear in the "company_name" field, NEVER in the "description" field.
- **Write as a company profile**, not a technology description

### Content Guidelines:
1. Describe what the company DOES (products/services)
2. Length: 100-300 words
3. Write in English only

Output ONLY a JSON object in this exact format:
{{"company_name": "Your Company Name", "description": "The full company description WITHOUT the company name..."}}

Do not include any other text, explanations, or markdown formatting."""
