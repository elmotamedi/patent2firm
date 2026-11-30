PROMPT_TEMPLATE = """You are an expert at creating realistic company descriptions for business classification datasets.

## Task
Based on the patent application below, write a description of the **company that would have filed this patent**. The company should operate in the "{sic_label}" industry sector.

## Patent Application
{cpc_examples}

## Reference: How Company Descriptions Are Written
Below are examples of how company descriptions in this sector are typically written. Use these as style references for tone, vocabulary, and level of detail:

{sic_examples}

## Requirements
1. **Invent a unique company name** that fits the patent's technology domain
2. **Describe the company's core business and activities** that would lead them to file this patent
3. **The company must plausibly be the inventor/owner** of the patent technology above
4. **Match the writing style** of the reference examples
5. **Be specific** - include details like products, services, target markets, or specializations
6. **Length:** 100-300 words
7. Write the output in English only.

Output ONLY a JSON object in this exact format:
{{"company_name": "Your Company Name", "description": "The full company description..."}}

Do not include any other text, explanations, or markdown formatting."""


PROMPT_TEMPLATE_V2 = """You are an expert at creating realistic company descriptions for business classification datasets.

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
- **Bad examples:** "TechInnovations Global", "Smart Solutions Inc.", "Advanced Systems Technologies"

### Description Rules:
- **DO NOT copy or paraphrase patent text** - the patents show the technology DOMAIN only
- **DO NOT mention patents, inventions, or R&D activities** unless typical for the industry
- **Write as a company profile**, not a technology description
- **Include concrete details:** products, services, customers, markets, history, size indicators
- **Match the writing style** of the reference examples exactly

### Content Guidelines:
1. Describe what the company DOES (products/services), not what it invents
2. Mention target customers or markets
3. Include operational details (manufacturing, distribution, specializations)
4. Keep the same level of technical detail as reference examples
5. Length: 100-300 words
6. Write in English only

Output ONLY a JSON object in this exact format:
{{"company_name": "Your Company Name", "description": "The full company description..."}}

Do not include any other text, explanations, or markdown formatting."""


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


PROMPT_RENAME_COMPANY = """You are an expert at creating realistic, unique company names.

## Context
A company name "{original_name}" was generated but is too similar to existing company names.
We need alternative names that are unique but still fit the company's profile.

## Company Information
- **Industry:** {sic_label}
- **Location:** {location}
- **Year Established:** {year_established}
- **Description:** {description}

**IMPORTANT:** If location or year is "Unknown" or missing, randomly generate a realistic one.

## Your Task
Generate 7 alternative company names using different strategies:

### Creative Alternatives (names 1-3):
Generate 3 names that **naturally incorporate** location or era into a creative, authentic-sounding name:
- **Geographic reference:** Use city name, region, or local landmark (e.g., "Bay Area Transit", "Firenze Leather House")
- **Founder-style with location:** Combine a plausible founder name with location hint (e.g., "Marcelli & Sons Florence")
- **Era/Heritage reference:** Reference the founding decade or era (e.g., "'70s Classics Leather")
- **Local language touch:** Use words from the local language (e.g., "Casa del Cuoio" for Italian leather)
- **Abbreviated location:** Use initials or short forms (e.g., "SFC Transit" for San Francisco)

### Simple Appended Alternatives (names 4-6):
Generate 3 names by appending location/year to the original name:
- **name_4:** Append location only: "{original_name} [Location]" (e.g., "Meridian Optics Florence")
- **name_5:** Append year only: "{original_name} [Year]" (e.g., "Meridian Optics 1990")
- **name_6:** Append both: "{original_name} [Location] [Year]" (e.g., "Meridian Optics Florence 1990")

### Acronym Alternative (name 7):
- **name_7:** Append an acronym formed from the **first letters of key words** in the description (e.g., if description mentions "Commercial Automotive Repairs", append "CAR" → "Meridian Optics CAR")

## BANNED words (do NOT use):
Solutions, Innovation, Innovative, Technologies, Systems, Global, Advanced, Smart, Tech, Pro, Plus, Labs, Group, International

## Examples of Good Transformations:
- "EcoCharge Transit" (San Francisco, 2015) with description about "Electric Urban Buses":
  - name_1: "Bay Bridge Electric Transit"
  - name_2: "Golden Gate Coaches"
  - name_3: "SFC Green Lines"
  - name_4: "EcoCharge Transit San Francisco"
  - name_5: "EcoCharge Transit 2015"
  - name_6: "EcoCharge Transit San Francisco 2015"
  - name_7: "EcoCharge Transit EUB"

Output ONLY a JSON object with exactly 7 name suggestions:
{{"name_1": "Creative Name 1", "name_2": "Creative Name 2", "name_3": "Creative Name 3", "name_4": "Original + Location", "name_5": "Original + Year", "name_6": "Original + Location + Year", "name_7": "Original + Acronym"}}

Do not include any other text, explanations, or markdown formatting."""
