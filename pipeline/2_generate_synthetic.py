#!/usr/bin/env python3
"""
Generate Synthetic Company Profiles using LLM 

- Samples 2-3 CPC patents instead of 1 to encourage generalization
- Uses improved prompt templates that avoid generic names and patent copying
- Stores multiple CPC codes/texts in output

This script uses OpenAI's GPT to generate synthetic company descriptions by:
1. Loading the SIC-CPC mapping from Step 2 (underperforming classes)
2. For each generation, randomly sampling SIC examples from source data
3. For each generation, randomly sampling 2-3 CPC patents from source data
4. Using LLM to generate a company description based on the technology domain

Input:
  - sic_cpc_f1_mapping.json: Mapping of underperforming SIC classes to CPC codes
  - SIC source data (parquet): Real company descriptions
  - CPC source data (parquet): Patent texts

Output:
  - synthetic_companies.csv: Generated synthetic company data
"""

import json
import os
import time
import re
import random
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Set
from difflib import SequenceMatcher
from openai import OpenAI
from dotenv import load_dotenv
from prompts import PROMPT_TEMPLATE_V3, PROMPT_RENAME_COMPANY

# Load environment variables from .env file
load_dotenv()

# =========================== CONFIG ===========================
# Input: mapping
MAPPING_JSON = "outputs/1_targets/sic_cpc_f1_mapping.json"

# Input - Source data
SIC_DATA_PATH = "data/classification_data/train_dataset.parquet"
CPC_DATA_PATH = "data/classification_data/train_CPC_dataset_commons.parquet"

# Output
OUTPUT_DIR = "outputs/2_synthetic"
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "synthetic_companies.csv")

# LLM Config
MODEL_NAME = "openai/gpt-4o-mini"  # OpenRouter format: provider/model
TEMPERATURE = 0.8
MAX_TOKENS = 500

# Generation Config
NUM_SYNTHETIC_PER_CLASS = 250  # Number of synthetic companies to generate per weak class
NUM_SIC_STYLE_EXAMPLES = 2  # Number of SIC examples for style reference
NUM_CPC_PATENTS = 3  # Number of CPC patents to sample (v2: use multiple for generalization)
RATE_LIMIT_DELAY = 0.2  # Seconds between API calls to avoid rate limiting

# Append mode: if True, adds to existing data; if False, overwrites
APPEND_MODE = True

# Checkpoint: save every N rows to avoid data loss
CHECKPOINT_INTERVAL = 20

# Test mode
TEST_MODE = False
TEST_NUM_CLASSES = 2  # Only process first N classes in test mode
# ===============================================================


def load_json(path: str) -> Dict:
    """Load JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_existing_data(csv_path: str) -> Tuple[pd.DataFrame, int]:
    """Load existing generated data if it exists."""
    if os.path.exists(csv_path):
        existing_df = pd.read_csv(csv_path)
        next_id = existing_df['id'].max() + 1 if len(existing_df) > 0 else 0
        print(f"      Loaded {len(existing_df)} existing records (next ID: {next_id})")
        return existing_df, next_id
    return pd.DataFrame(), 0


def count_existing_per_class(existing_df: pd.DataFrame) -> Dict[str, int]:
    """Count how many synthetic examples exist per SIC label."""
    if existing_df.empty:
        return {}
    return existing_df.groupby('sic_label').size().to_dict()


def parse_json_response(response_text: str) -> Dict[str, Optional[str]]:
    """Parse the JSON response from LLM. Returns dict with company_name and description."""
    result = {'company_name': None, 'description': None}

    def extract_fields(data: dict) -> Dict[str, Optional[str]]:
        return {
            'company_name': data.get('company_name'),
            'description': data.get('description')
        }

    try:
        data = json.loads(response_text)
        return extract_fields(data)
    except json.JSONDecodeError:
        # Try to extract JSON from markdown code block
        json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response_text, re.DOTALL)
        if json_match:
            try:
                data = json.loads(json_match.group(1))
                return extract_fields(data)
            except json.JSONDecodeError:
                pass
        # Try to find JSON object in the text
        json_match = re.search(r'\{[^{}]*"company_name"[^{}]*\}', response_text, re.DOTALL)
        if json_match:
            try:
                data = json.loads(json_match.group(0))
                return extract_fields(data)
            except json.JSONDecodeError:
                pass
    return result


def check_name_similarity(new_name: str, existing_names: Set[str], threshold: float = 0.5) -> str:
    """
    Check if new name is too similar to existing names.
    Returns: 'exact' if exact match, 'sim' if similar, '' if unique.
    """
    new_lower = new_name.lower().strip()

    # Check exact match first
    if new_lower in existing_names:
        return 'exact'

    # Check fuzzy similarity
    for existing in existing_names:
        # Skip invalid entries (NaN values become floats)
        if not isinstance(existing, str):
            continue
        ratio = SequenceMatcher(None, new_lower, existing).ratio()
        if ratio > threshold:
            return 'sim'
    return ''


def extract_location_from_description(description: str) -> Optional[str]:
    """
    Extract location information from company description.
    Looks for patterns like "based in [City]", "headquartered in [City]", "[City], [State]", etc.
    """
    # Common location patterns
    patterns = [
        r'(?:based|headquartered|located|founded|established)\s+in\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?(?:,\s*[A-Z]{2})?)',
        r'(?:from|in)\s+([A-Z][a-z]+(?:,\s*[A-Z]{2}))',
        r'([A-Z][a-z]+(?:,\s*[A-Z]{2})?)-based',
        r'serves\s+(?:the\s+)?([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+(?:area|region|market)',
    ]

    for pattern in patterns:
        match = re.search(pattern, description)
        if match:
            location = match.group(1).strip()
            # Clean up location (remove trailing punctuation)
            location = re.sub(r'[,.\s]+$', '', location)
            if len(location) > 2:  # Avoid single letters or state codes alone
                return location

    # Fallback: look for common US states or cities
    us_locations = [
        'New York', 'Los Angeles', 'Chicago', 'Houston', 'Phoenix', 'Philadelphia',
        'San Antonio', 'San Diego', 'Dallas', 'San Jose', 'Austin', 'Jacksonville',
        'San Francisco', 'Seattle', 'Denver', 'Boston', 'Detroit', 'Portland',
        'California', 'Texas', 'Florida', 'New Jersey', 'Pennsylvania', 'Ohio',
        'Illinois', 'Georgia', 'Michigan', 'Arizona', 'Massachusetts', 'Colorado'
    ]

    for loc in us_locations:
        if loc in description:
            return loc

    return None


def extract_year_from_description(description: str) -> Optional[str]:
    """
    Extract founding year or other significant year from company description.
    """
    # Look for founding year patterns
    patterns = [
        r'(?:founded|established|since|started)\s+(?:in\s+)?(\d{4})',
        r'(\d{4})\s+(?:founding|establishment)',
        r'(?:over|more than)\s+(\d+)\s+years',  # Will convert to approximate year
    ]

    for i, pattern in enumerate(patterns):
        match = re.search(pattern, description, re.IGNORECASE)
        if match:
            if i == 2:  # "over X years" pattern
                years_ago = int(match.group(1))
                from datetime import datetime
                approx_year = datetime.now().year - years_ago
                return str(approx_year)
            else:
                year = match.group(1)
                # Validate it's a reasonable year (1800-2025)
                if 1800 <= int(year) <= 2025:
                    return year

    return None


def generate_alternative_names(client: OpenAI, original_name: str, sic_label: str,
                               location: Optional[str], year: Optional[str],
                               description: str) -> List[str]:
    """
    Use LLM to generate creative alternative names based on company context.
    Returns list of up to 7 alternative name suggestions:
    - names 1-3: Creative alternatives with natural location/year integration
    - name 4: Original + Location appended
    - name 5: Original + Year appended
    - name 6: Original + Location + Year appended
    - name 7: Original + Acronym from description
    """
    # Build the rename prompt
    prompt = PROMPT_RENAME_COMPANY.format(
        original_name=original_name,
        sic_label=sic_label,
        location=location or "Unknown",
        year_established=year or "Unknown",
        description=description[:500]  # Truncate to avoid token limits
    )

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.8,  # Slightly lower for more consistent output format
            max_tokens=350  # Increased for 7 names
        )
        if response.choices and len(response.choices) > 0:
            response_text = response.choices[0].message.content.strip()
            # Parse the JSON response
            try:
                data = json.loads(response_text)
                names = []
                for key in ['name_1', 'name_2', 'name_3', 'name_4', 'name_5', 'name_6', 'name_7']:
                    if key in data and data[key]:
                        names.append(data[key])
                return names
            except json.JSONDecodeError:
                pass
    except Exception as e:
        print(f"[RENAME ERROR: {e}]", end=" ", flush=True)

    return []


def make_name_unique(company_name: str, location: Optional[str], year: Optional[str],
                     description: str, existing_names: Set[str], threshold: float = 0.5,
                     client: Optional[OpenAI] = None, sic_label: str = "") -> Optional[str]:
    """
    Try to make a similar company name unique.
    1. First tries LLM-generated creative alternatives (if client provided)
    2. Falls back to simple location/year appending
    Returns the modified name if successful, or None if all strategies failed.
    """
    # Use provided location/year, or try to extract from description as fallback
    loc = location if location else extract_location_from_description(description)
    yr = year if year else extract_year_from_description(description)

    # Strategy 1: Use LLM to generate creative alternative names
    if client and (loc or yr):
        alternative_names = generate_alternative_names(
            client, company_name, sic_label, loc, yr, description
        )
        # Check each alternative for uniqueness
        for alt_name in alternative_names:
            similarity = check_name_similarity(alt_name, existing_names, threshold)
            if not similarity:
                return alt_name

    # Strategy 2: Fallback to simple appending
    # Try adding location
    if loc:
        new_name = f"{company_name} of {loc}"
        similarity = check_name_similarity(new_name, existing_names, threshold)
        if not similarity:
            return new_name

    # Try adding year
    if yr:
        new_name = f"{company_name} ({yr})"
        similarity = check_name_similarity(new_name, existing_names, threshold)
        if not similarity:
            return new_name

        # Try with both location and year
        if loc:
            new_name = f"{company_name} of {loc} ({yr})"
            similarity = check_name_similarity(new_name, existing_names, threshold)
            if not similarity:
                return new_name

    # Nothing worked, return None to indicate caller should use fallback (e.g., row number)
    return None


def get_sic_label_normalized(sic_label_col):
    """Extract normalized SIC label from column (handles list/array/string)."""
    if isinstance(sic_label_col, (list, np.ndarray)):
        return str(sic_label_col[0]).lower().strip() if len(sic_label_col) > 0 else ""
    return str(sic_label_col).lower().strip()


def build_sic_index(sic_df: pd.DataFrame) -> Dict[str, List[int]]:
    """Build index of SIC data by normalized label for fast lookup."""
    print("      Building SIC index by label...")
    index = {}
    for idx in range(len(sic_df)):
        label = get_sic_label_normalized(sic_df.iloc[idx]['sic_label'])
        if label not in index:
            index[label] = []
        index[label].append(idx)
    print(f"      Indexed {len(index)} unique SIC labels")
    return index


def get_cpc_prefix(cpc_code: str) -> str:
    """Extract CPC prefix (e.g., 'A47D' from 'A47D9/057')."""
    # Remove section after '/' and take first 4 chars
    code = cpc_code.split('/')[0]
    return code[:4] if len(code) >= 4 else code


def build_cpc_index(cpc_df: pd.DataFrame, target_cpc_codes: set) -> Dict[str, List[int]]:
    """Build index of CPC data by prefix for fast lookup."""
    print("      Building CPC index by prefix...")
    index = {}

    for idx in range(len(cpc_df)):
        cpc_codes = cpc_df.iloc[idx]['cpc_code']
        if isinstance(cpc_codes, (list, np.ndarray)):
            for code in cpc_codes:
                prefix = get_cpc_prefix(str(code))
                # Only index if this prefix matches a target CPC code
                if prefix in target_cpc_codes or any(prefix.startswith(t) or t.startswith(prefix) for t in target_cpc_codes):
                    if prefix not in index:
                        index[prefix] = []
                    index[prefix].append(idx)
                    break  # Only add once per row

    print(f"      Indexed {len(index)} CPC prefixes")
    return index


def sample_sic_examples(sic_df: pd.DataFrame, sic_index: Dict[str, List[int]],
                        sic_label_normalized: str, num_examples: int) -> List[Dict]:
    """Randomly sample SIC examples for a given label."""
    if sic_label_normalized not in sic_index:
        return []

    indices = sic_index[sic_label_normalized]
    sample_size = min(num_examples, len(indices))
    sampled_indices = random.sample(indices, sample_size)

    examples = []
    for idx in sampled_indices:
        row = sic_df.iloc[idx]
        text = str(row['text']).strip()
        sic_code = row['sic_code']
        if isinstance(sic_code, (list, np.ndarray)):
            sic_code = str(sic_code[0]) if len(sic_code) > 0 else ""
        examples.append({
            'text': text,
            'sic_code': str(sic_code)
        })
    return examples


def is_english_text(text: str) -> bool:
    """Check if text is primarily English (no significant non-ASCII characters)."""
    if not text:
        return False
    # Count non-ASCII characters (excluding common punctuation)
    non_ascii_count = sum(1 for c in text if ord(c) > 127)
    # If more than 5% non-ASCII, consider it non-English
    return non_ascii_count / len(text) < 0.05


def sample_cpc_examples(cpc_df: pd.DataFrame, cpc_index: Dict[str, List[int]],
                        target_cpc_codes: List[str], num_patents: int = 3,
                        max_attempts_per_patent: int = 10) -> List[Dict]:
    """
    Randomly sample multiple English CPC patent examples for given CPC codes.

    V2 improvement: Returns 2-3 patents instead of 1 to encourage generalization.
    """
    # Collect all available indices from all matching CPC codes
    all_available_indices = []
    matched_prefixes = {}

    for cpc_code in target_cpc_codes:
        # Try exact match first
        if cpc_code in cpc_index:
            for idx in cpc_index[cpc_code]:
                if idx not in matched_prefixes:
                    all_available_indices.append(idx)
                    matched_prefixes[idx] = cpc_code
        # Try prefix match
        for prefix in cpc_index:
            if prefix.startswith(cpc_code) or cpc_code.startswith(prefix):
                for idx in cpc_index[prefix]:
                    if idx not in matched_prefixes:
                        all_available_indices.append(idx)
                        matched_prefixes[idx] = prefix

    if not all_available_indices:
        return []

    # Shuffle and try to find English patents
    random.shuffle(all_available_indices)

    examples = []
    attempts = 0
    max_total_attempts = num_patents * max_attempts_per_patent

    for idx in all_available_indices:
        if len(examples) >= num_patents:
            break
        if attempts >= max_total_attempts:
            break

        attempts += 1
        row = cpc_df.iloc[idx]
        text = str(row['text']).strip()

        # Check if text is primarily English
        if is_english_text(text):
            cpc_code = row['cpc_code']
            if isinstance(cpc_code, (list, np.ndarray)):
                cpc_code = str(cpc_code[0]) if len(cpc_code) > 0 else matched_prefixes.get(idx, '')

            examples.append({
                'text': text,
                'cpc_code': str(cpc_code)
            })

    return examples


def format_sic_examples(examples: List[Dict]) -> str:
    """Format SIC examples for the prompt."""
    if not examples:
        return "No examples available."

    formatted = []
    for i, ex in enumerate(examples, 1):
        text = ex.get('text', '').strip()
        if len(text) > 800:
            text = text[:800] + "..."
        formatted.append(f"**Example {i}:**\n{text}")

    return "\n\n".join(formatted)


def format_cpc_examples(cpc_examples: List[Dict]) -> str:
    """Format multiple CPC patent examples for the prompt."""
    if not cpc_examples:
        return "No patent examples available."

    formatted = []
    for i, ex in enumerate(cpc_examples, 1):
        text = ex.get('text', '').strip()
        cpc_code = ex.get('cpc_code', '')

        # Shorter text per patent since we have multiple
        if len(text) > 600:
            text = text[:600] + "..."

        formatted.append(f"**Patent {i}** (CPC: {cpc_code}):\n{text}")

    return "\n\n---\n\n".join(formatted)


def build_prompt(sic_label: str, sic_examples: List[Dict], cpc_examples: List[Dict]) -> str:
    """Build the prompt for LLM generation using v2 template."""
    sic_text = format_sic_examples(sic_examples)
    cpc_text = format_cpc_examples(cpc_examples)

    return PROMPT_TEMPLATE_V3.format(
        sic_label=sic_label,
        sic_examples=sic_text,
        cpc_examples=cpc_text
    )


def generate_synthetic_company(client: OpenAI, prompt: str) -> Optional[str]:
    """Generate a synthetic company description using OpenAI."""
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS
        )
        if response.choices and len(response.choices) > 0:
            return response.choices[0].message.content.strip()
        return None
    except Exception as e:
        print(f"    Error generating: {e}")
        return None


def main():
    print("=" * 60)
    print("Step 4 v2: Generate Synthetic Company Profiles")
    print(f"Mode: {'APPEND' if APPEND_MODE else 'OVERWRITE'}")
    print(f"Target: {NUM_SYNTHETIC_PER_CLASS} examples per class")
    print(f"Model: {MODEL_NAME}")
    print(f"CPC Patents per generation: {NUM_CPC_PATENTS}")
    if TEST_MODE:
        print(f"*** TEST MODE: Processing only {TEST_NUM_CLASSES} classes ***")
    print("=" * 60)

    # Check for API key
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        print("\nError: OPENROUTER_API_KEY environment variable not set.")
        print("Please set it in your .env file: OPENROUTER_API_KEY=sk-or-v1-...")
        print("Or with: $env:OPENROUTER_API_KEY='your-api-key' (PowerShell)")
        return

    # Initialize client (OpenRouter is OpenAI-API-compatible)
    print(f"\nInitializing OpenRouter client...")
    client = OpenAI(
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
    )

    # Load mapping from Step 2
    print(f"\n[1/5] Loading SIC-CPC mapping from: {MAPPING_JSON}")
    if not os.path.exists(MAPPING_JSON):
        print(f"Error: Mapping file not found: {MAPPING_JSON}")
        return
    mapping_data = load_json(MAPPING_JSON)
    all_classes = mapping_data['classes']
    underperforming = [c for c in all_classes if c.get('is_underperforming', False)]
    print(f"      Total classes: {len(all_classes)}, Underperforming: {len(underperforming)}")

    # Load SIC source data
    print(f"\n[2/5] Loading SIC source data from: {SIC_DATA_PATH}")
    if not os.path.exists(SIC_DATA_PATH):
        print(f"Error: SIC data not found: {SIC_DATA_PATH}")
        return
    sic_df = pd.read_parquet(SIC_DATA_PATH)
    print(f"      Loaded {len(sic_df)} SIC records")

    # Build SIC index
    sic_index = build_sic_index(sic_df)

    # Load CPC source data
    print(f"\n[3/5] Loading CPC source data from: {CPC_DATA_PATH}")
    if not os.path.exists(CPC_DATA_PATH):
        print(f"Error: CPC data not found: {CPC_DATA_PATH}")
        return
    cpc_df = pd.read_parquet(CPC_DATA_PATH)
    print(f"      Loaded {len(cpc_df)} CPC records")

    # Collect all target CPC codes
    target_cpc_codes = set()
    for cls in underperforming:
        target_cpc_codes.update(cls.get('cpc_codes', []))
    print(f"      Target CPC codes: {len(target_cpc_codes)}")

    # Build CPC index
    cpc_index = build_cpc_index(cpc_df, target_cpc_codes)

    # Load existing data if in append mode
    print(f"\n[4/5] Checking existing data...")
    csv_path = OUTPUT_CSV
    if TEST_MODE:
        csv_path = OUTPUT_CSV.replace('.csv', '_TEST.csv')

    existing_df = pd.DataFrame()
    global_id = 0
    existing_counts = {}

    if APPEND_MODE:
        existing_df, global_id = load_existing_data(csv_path)
        existing_counts = count_existing_per_class(existing_df)
        if existing_counts:
            print(f"      Existing examples per class: {dict(list(existing_counts.items())[:3])}...")
    else:
        print("      Overwrite mode - starting fresh")

    # Limit classes in test mode
    classes_to_process = underperforming
    if TEST_MODE:
        classes_to_process = classes_to_process[:TEST_NUM_CLASSES]
        print(f"      (Test mode: processing {len(classes_to_process)} classes)")

    # Calculate how many to generate per class
    to_generate = {}
    total_calls = 0
    for cls in classes_to_process:
        sic_label = cls['sic_label']
        existing = existing_counts.get(sic_label, 0)
        needed = max(0, NUM_SYNTHETIC_PER_CLASS - existing)
        to_generate[sic_label] = needed
        total_calls += needed

    print(f"\n[5/5] Generating synthetic companies...")
    print(f"      Total API calls needed: {total_calls}")
    if total_calls == 0:
        print("      All classes already have enough examples!")
        return
    print("=" * 60)

    results = []
    hf_rows = []
    total_generated = 0
    total_failed = 0
    total_duplicates = 0
    call_times = []
    start_time = time.time()
    current_call = 0

    # Track all generated company names to avoid duplicates
    used_names: Set[str] = set()
    # Load existing names from previous runs (filter out NaN values)
    if not existing_df.empty and 'company_name' in existing_df.columns:
        valid_names = existing_df['company_name'].dropna().str.lower().str.strip()
        used_names = set(valid_names)
        print(f"      Loaded {len(used_names)} existing company names to avoid duplicates")

    MAX_RETRIES_FOR_DUPLICATE = 2  # Retry up to 2 times if name is duplicate

    for i, cls in enumerate(classes_to_process, 1):
        sic_label = cls['sic_label']
        sic_label_normalized = cls['sic_label_normalized']
        f1_score = cls['f1_score']
        sic_codes = cls.get('sic_codes', [])
        cpc_codes = cls.get('cpc_codes', [])
        num_to_generate = to_generate[sic_label]

        if num_to_generate == 0:
            print(f"\n[Class {i}/{len(classes_to_process)}] {sic_label[:40]}... - SKIPPED")
            continue

        print(f"\n[Class {i}/{len(classes_to_process)}]")
        print(f"  SIC Label: {sic_label[:60]}{'...' if len(sic_label) > 60 else ''}")
        print(f"  F1 Score: {f1_score:.4f}")
        print(f"  SIC codes: {sic_codes}, CPC codes: {cpc_codes}")
        print(f"  Existing: {existing_counts.get(sic_label, 0)}, To generate: {num_to_generate}")

        class_results = {
            'sic_label': sic_label,
            'f1_score': f1_score,
            'synthetic_companies': []
        }

        for j in range(num_to_generate):
            call_start = time.time()
            current_call += 1

            print(f"  Generating {j+1}/{num_to_generate} (call {current_call}/{total_calls})...", end=" ", flush=True)

            # Randomly sample SIC examples (fresh each time)
            sic_examples = sample_sic_examples(sic_df, sic_index, sic_label_normalized, NUM_SIC_STYLE_EXAMPLES)

            # Randomly sample multiple CPC examples (v2: 2-3 patents required)
            cpc_examples = sample_cpc_examples(cpc_df, cpc_index, cpc_codes, NUM_CPC_PATENTS)

            # Skip if no CPC patents found (v2 requires patents)
            if not cpc_examples:
                total_failed += 1
                print(f"SKIPPED (no CPC patents found)")
                continue

            # Build prompt
            prompt = build_prompt(sic_label, sic_examples, cpc_examples)

            # Generate
            response_text = generate_synthetic_company(client, prompt)
            call_duration = time.time() - call_start
            call_times.append(call_duration)

            if response_text:
                parsed = parse_json_response(response_text)
                company_name = parsed['company_name']
                description = parsed['description']

                if company_name and description:
                    # Check for duplicate/similar company names
                    retry_count = 0
                    similarity_type = check_name_similarity(company_name, used_names)
                    while similarity_type and retry_count < MAX_RETRIES_FOR_DUPLICATE:
                        retry_count += 1
                        total_duplicates += 1
                        print(f"DUPLICATE NAME '{company_name}', retrying ({retry_count}/{MAX_RETRIES_FOR_DUPLICATE})...", end=" ", flush=True)

                        # Regenerate with fresh samples
                        sic_examples = sample_sic_examples(sic_df, sic_index, sic_label_normalized, NUM_SIC_STYLE_EXAMPLES)
                        cpc_examples = sample_cpc_examples(cpc_df, cpc_index, cpc_codes, NUM_CPC_PATENTS)
                        if not cpc_examples:
                            break
                        prompt = build_prompt(sic_label, sic_examples, cpc_examples)
                        response_text = generate_synthetic_company(client, prompt)
                        if response_text:
                            parsed = parse_json_response(response_text)
                            company_name = parsed['company_name']
                            description = parsed['description']
                            if not company_name or not description:
                                break
                        else:
                            break
                        time.sleep(RATE_LIMIT_DELAY)
                        similarity_type = check_name_similarity(company_name, used_names)

                    # If still duplicate after retries, append row number to make unique
                    if not company_name or not description:
                        print(f"SKIPPED (failed to generate valid response)")
                        continue
                    similarity_type = check_name_similarity(company_name, used_names)
                    if similarity_type:
                        # Simple solution: append the global row ID to make the name unique
                        unique_name = f"{company_name} {global_id}"
                        print(f"MADE UNIQUE: '{company_name}' -> '{unique_name}'...", end=" ", flush=True)
                        company_name = unique_name

                    sic_code = sic_codes[0] if sic_codes else ''

                    # Combine CPC info from all patents used
                    cpc_texts = [ex['text'] for ex in cpc_examples] if cpc_examples else []
                    cpc_codes_used = [ex['cpc_code'] for ex in cpc_examples] if cpc_examples else []

                    synthetic_entry = {
                        'id': f"{i-1}_{j}",
                        'company_name': company_name,
                        'description': description,
                        'cpc_texts': cpc_texts,
                        'cpc_codes': cpc_codes_used,
                        'sic_code': sic_code
                    }

                    class_results['synthetic_companies'].append(synthetic_entry)

                    # For CSV output
                    hf_rows.append({
                        'id': global_id,
                        'sic_code': sic_code,
                        'sic_label': sic_label,
                        'company_name': company_name,
                        'company_description': description
                    })
                    global_id += 1
                    total_generated += 1

                    # Add to used names set
                    used_names.add(company_name.lower().strip())

                    # Checkpoint save every N rows
                    if total_generated % CHECKPOINT_INTERVAL == 0:
                        os.makedirs(OUTPUT_DIR, exist_ok=True)
                        if APPEND_MODE and not existing_df.empty:
                            checkpoint_df = pd.concat([existing_df, pd.DataFrame(hf_rows)], ignore_index=True)
                        else:
                            checkpoint_df = pd.DataFrame(hf_rows)
                        checkpoint_df.to_csv(csv_path, index=False)
                        print(f"[CHECKPOINT SAVED: {len(checkpoint_df)} total rows]", end=" ", flush=True)

                    # Calculate ETA
                    avg_time = sum(call_times) / len(call_times)
                    remaining_calls = total_calls - current_call
                    eta_seconds = remaining_calls * avg_time
                    eta_str = str(timedelta(seconds=int(eta_seconds)))

                    print(f"OK ({call_duration:.1f}s) | {len(cpc_examples)} patents | ETA: {eta_str}")
                else:
                    total_failed += 1
                    print(f"PARSE_FAILED ({call_duration:.1f}s)")
                    print(f"    [DEBUG] Response: {response_text[:200]}...")
            else:
                total_failed += 1
                print(f"FAILED ({call_duration:.1f}s)")

            time.sleep(RATE_LIMIT_DELAY)

        results.append(class_results)
        print(f"  -> Generated {len(class_results['synthetic_companies'])} companies")

    # Total elapsed time
    total_elapsed = time.time() - start_time
    print(f"\n  Total time elapsed: {str(timedelta(seconds=int(total_elapsed)))}")

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"Classes processed:     {len(results)}")
    print(f"New generated:         {total_generated}")
    print(f"Duplicate retries:     {total_duplicates}")
    print(f"Failed:                {total_failed}")

    # Save results
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Combine with existing data if in append mode
    if APPEND_MODE and not existing_df.empty:
        new_df = pd.DataFrame(hf_rows)
        combined_df = pd.concat([existing_df, new_df], ignore_index=True)
        print(f"Combined:              {len(existing_df)} existing + {len(new_df)} new = {len(combined_df)} total")
    else:
        combined_df = pd.DataFrame(hf_rows)

    # Save to CSV
    if not combined_df.empty:
        combined_df.to_csv(csv_path, index=False)
        print(f"Saved: {csv_path}")

        # Show sample
        if hf_rows:
            print(f"\n{'='*60}")
            print("SAMPLE OUTPUT (first new generated company):")
            print(f"{'='*60}")
            print(f"ID: {hf_rows[0]['id']}")
            print(f"SIC Code: {hf_rows[0]['sic_code']}")
            print(f"SIC Label: {hf_rows[0]['sic_label'][:50]}...")
            print(f"Company Name: {hf_rows[0]['company_name']}")
            print(f"Description: {hf_rows[0]['company_description'][:300]}...")

        # Show final counts
        print(f"\n{'='*60}")
        print("EXAMPLES PER CLASS (after this run):")
        print(f"{'='*60}")
        final_counts = combined_df.groupby('sic_label').size().to_dict()
        for label, count in list(final_counts.items())[:10]:
            print(f"  {label[:50]}...: {count}")
        if len(final_counts) > 10:
            print(f"  ... and {len(final_counts) - 10} more classes")

    print(f"\n{'='*60}")
    print("DONE!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
