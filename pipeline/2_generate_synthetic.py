import argparse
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
from prompts import (
    PROMPT_TEMPLATE_V3,
    PROMPT_TEMPLATE_V3_SICONLY,
    PROMPT_TEMPLATE_V3_LABELONLY,
    PROMPT_RENAME_COMPANY,
)

load_dotenv()

MAPPING_JSON = "outputs/1_targets/sic_cpc_f1_mapping.json"

SIC_DATA_PATH = "data/classification_data/train_dataset.parquet"
CPC_DATA_PATH = "data/classification_data/train_CPC_dataset_commons.parquet"

OUTPUT_DIR = "outputs/2_synthetic"
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "synthetic_companies.csv")

MODEL_NAME = "openai/gpt-4o-mini"
TEMPERATURE = 0.8
MAX_TOKENS = 500

NUM_SYNTHETIC_PER_CLASS = 250
NUM_SIC_STYLE_EXAMPLES = 2
NUM_CPC_PATENTS = 3
RATE_LIMIT_DELAY = 0.2

APPEND_MODE = True

CHECKPOINT_INTERVAL = 20

TEST_MODE = False
TEST_NUM_CLASSES = 2

CONDITIONS = {
    "full":      {"template": PROMPT_TEMPLATE_V3,           "use_cpc": True,  "use_sic_examples": True,  "output_dir": "outputs/2_synthetic"},
    "siconly":   {"template": PROMPT_TEMPLATE_V3_SICONLY,   "use_cpc": False, "use_sic_examples": True,  "output_dir": "outputs/2_synthetic_siconly"},
    "labelonly": {"template": PROMPT_TEMPLATE_V3_LABELONLY, "use_cpc": False, "use_sic_examples": False, "output_dir": "outputs/2_synthetic_labelonly"},
}
CONDITION = "full"
REAL_CUTOFF = 1000


def load_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_existing_data(csv_path: str) -> Tuple[pd.DataFrame, int]:
    if os.path.exists(csv_path):
        existing_df = pd.read_csv(csv_path)
        next_id = existing_df['id'].max() + 1 if len(existing_df) > 0 else 0
        print(f"      Loaded {len(existing_df)} existing records (next ID: {next_id})")
        return existing_df, next_id
    return pd.DataFrame(), 0


def count_existing_per_class(existing_df: pd.DataFrame) -> Dict[str, int]:
    if existing_df.empty:
        return {}
    return existing_df.groupby('sic_label').size().to_dict()


def parse_json_response(response_text: str) -> Dict[str, Optional[str]]:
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
        json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response_text, re.DOTALL)
        if json_match:
            try:
                data = json.loads(json_match.group(1))
                return extract_fields(data)
            except json.JSONDecodeError:
                pass
        json_match = re.search(r'\{[^{}]*"company_name"[^{}]*\}', response_text, re.DOTALL)
        if json_match:
            try:
                data = json.loads(json_match.group(0))
                return extract_fields(data)
            except json.JSONDecodeError:
                pass
    return result


def check_name_similarity(new_name: str, existing_names: Set[str], threshold: float = 0.5) -> str:
    new_lower = new_name.lower().strip()

    if new_lower in existing_names:
        return 'exact'

    for existing in existing_names:
        if not isinstance(existing, str):
            continue
        ratio = SequenceMatcher(None, new_lower, existing).ratio()
        if ratio > threshold:
            return 'sim'
    return ''


def extract_location_from_description(description: str) -> Optional[str]:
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
            location = re.sub(r'[,.\s]+$', '', location)
            if len(location) > 2:
                return location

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
    patterns = [
        r'(?:founded|established|since|started)\s+(?:in\s+)?(\d{4})',
        r'(\d{4})\s+(?:founding|establishment)',
        r'(?:over|more than)\s+(\d+)\s+years',
    ]

    for i, pattern in enumerate(patterns):
        match = re.search(pattern, description, re.IGNORECASE)
        if match:
            if i == 2:
                years_ago = int(match.group(1))
                from datetime import datetime
                approx_year = datetime.now().year - years_ago
                return str(approx_year)
            else:
                year = match.group(1)
                if 1800 <= int(year) <= 2025:
                    return year

    return None


def generate_alternative_names(client: OpenAI, original_name: str, sic_label: str,
                               location: Optional[str], year: Optional[str],
                               description: str) -> List[str]:
    prompt = PROMPT_RENAME_COMPANY.format(
        original_name=original_name,
        sic_label=sic_label,
        location=location or "Unknown",
        year_established=year or "Unknown",
        description=description[:500]
    )

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.8,
            max_tokens=350
        )
        if response.choices and len(response.choices) > 0:
            response_text = response.choices[0].message.content.strip()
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
    loc = location if location else extract_location_from_description(description)
    yr = year if year else extract_year_from_description(description)

    if client and (loc or yr):
        alternative_names = generate_alternative_names(
            client, company_name, sic_label, loc, yr, description
        )
        for alt_name in alternative_names:
            similarity = check_name_similarity(alt_name, existing_names, threshold)
            if not similarity:
                return alt_name

    if loc:
        new_name = f"{company_name} of {loc}"
        similarity = check_name_similarity(new_name, existing_names, threshold)
        if not similarity:
            return new_name

    if yr:
        new_name = f"{company_name} ({yr})"
        similarity = check_name_similarity(new_name, existing_names, threshold)
        if not similarity:
            return new_name

        if loc:
            new_name = f"{company_name} of {loc} ({yr})"
            similarity = check_name_similarity(new_name, existing_names, threshold)
            if not similarity:
                return new_name

    return None


def get_sic_label_normalized(sic_label_col):
    if isinstance(sic_label_col, (list, np.ndarray)):
        return str(sic_label_col[0]).lower().strip() if len(sic_label_col) > 0 else ""
    return str(sic_label_col).lower().strip()


def build_sic_index(sic_df: pd.DataFrame) -> Dict[str, List[int]]:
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
    code = cpc_code.split('/')[0]
    return code[:4] if len(code) >= 4 else code


def build_cpc_index(cpc_df: pd.DataFrame, target_cpc_codes: set) -> Dict[str, List[int]]:
    print("      Building CPC index by prefix...")
    index = {}

    for idx in range(len(cpc_df)):
        cpc_codes = cpc_df.iloc[idx]['cpc_code']
        if isinstance(cpc_codes, (list, np.ndarray)):
            for code in cpc_codes:
                prefix = get_cpc_prefix(str(code))
                if prefix in target_cpc_codes or any(prefix.startswith(t) or t.startswith(prefix) for t in target_cpc_codes):
                    if prefix not in index:
                        index[prefix] = []
                    index[prefix].append(idx)
                    break

    print(f"      Indexed {len(index)} CPC prefixes")
    return index


def sample_sic_examples(sic_df: pd.DataFrame, sic_index: Dict[str, List[int]],
                        sic_label_normalized: str, num_examples: int) -> List[Dict]:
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
    if not text:
        return False
    non_ascii_count = sum(1 for c in text if ord(c) > 127)
    return non_ascii_count / len(text) < 0.05


def sample_cpc_examples(cpc_df: pd.DataFrame, cpc_index: Dict[str, List[int]],
                        target_cpc_codes: List[str], num_patents: int = 3,
                        max_attempts_per_patent: int = 10) -> List[Dict]:
    all_available_indices = []
    matched_prefixes = {}

    for cpc_code in target_cpc_codes:
        if cpc_code in cpc_index:
            for idx in cpc_index[cpc_code]:
                if idx not in matched_prefixes:
                    all_available_indices.append(idx)
                    matched_prefixes[idx] = cpc_code
        for prefix in cpc_index:
            if prefix.startswith(cpc_code) or cpc_code.startswith(prefix):
                for idx in cpc_index[prefix]:
                    if idx not in matched_prefixes:
                        all_available_indices.append(idx)
                        matched_prefixes[idx] = prefix

    if not all_available_indices:
        return []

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
    if not cpc_examples:
        return "No patent examples available."

    formatted = []
    for i, ex in enumerate(cpc_examples, 1):
        text = ex.get('text', '').strip()
        cpc_code = ex.get('cpc_code', '')

        if len(text) > 600:
            text = text[:600] + "..."

        formatted.append(f"**Patent {i}** (CPC: {cpc_code}):\n{text}")

    return "\n\n---\n\n".join(formatted)


def build_prompt(sic_label: str, sic_examples: List[Dict], cpc_examples: List[Dict]) -> str:
    sic_text = format_sic_examples(sic_examples)
    cpc_text = format_cpc_examples(cpc_examples)

    return CONDITIONS[CONDITION]["template"].format(
        sic_label=sic_label,
        sic_examples=sic_text,
        cpc_examples=cpc_text
    )


def generate_synthetic_company(client: OpenAI, prompt: str) -> Optional[str]:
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


def parse_args():
    parser = argparse.ArgumentParser(description="Generate synthetic company profiles")
    parser.add_argument("--condition", choices=sorted(CONDITIONS), default=CONDITION,
                        help="Grounding used in the prompt (default: full = paper method)")
    parser.add_argument("--dry_run", action="store_true",
                        help="Print the prompt for the first target class and exit (no API call)")
    parser.add_argument("--workers", type=int, default=1,
                        help="Concurrent API calls (default 1 = original sequential loop)")
    parser.add_argument("--cpc_data", default=CPC_DATA_PATH,
                        help="Path to train_CPC_dataset_commons.parquet (condition full only)")
    return parser.parse_args()


def generate_parallel(client, classes_to_process, to_generate, sample_examples,
                      existing_df, global_id, csv_path, workers, max_retries):
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed

    use_cpc = CONDITIONS[CONDITION]["use_cpc"]
    lock = threading.Lock()
    used_names: Set[str] = set()
    if not existing_df.empty and 'company_name' in existing_df.columns:
        used_names = set(existing_df['company_name'].dropna().str.lower().str.strip())
    hf_rows = []
    state = {"global_id": global_id, "generated": 0, "failed": 0, "duplicates": 0}
    total_jobs = sum(to_generate.values())
    start_time = time.time()

    def save():
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        if APPEND_MODE and not existing_df.empty:
            df = pd.concat([existing_df, pd.DataFrame(hf_rows)], ignore_index=True)
        else:
            df = pd.DataFrame(hf_rows)
        df.to_csv(csv_path, index=False)
        return df

    def call_llm(cls):
        with lock:
            sic_examples, cpc_examples = sample_examples(cls['sic_label_normalized'], cls.get('cpc_codes', []))
        if use_cpc and not cpc_examples:
            return "no_cpc"
        response_text = generate_synthetic_company(client, build_prompt(cls['sic_label'], sic_examples, cpc_examples))
        time.sleep(RATE_LIMIT_DELAY)
        if not response_text:
            return None
        parsed = parse_json_response(response_text)
        return parsed['company_name'], parsed['description']

    def job(cls):
        result = call_llm(cls)
        if not isinstance(result, tuple) or not result[0] or not result[1]:
            return "failed"
        company_name, description = result

        retry_count = 0
        while True:
            with lock:
                similar = check_name_similarity(company_name, used_names)
                if similar and retry_count < max_retries:
                    state["duplicates"] += 1
                else:
                    if similar:
                        company_name = f"{company_name} {state['global_id']}"
                    sic_codes = cls.get('sic_codes', [])
                    hf_rows.append({
                        'id': state['global_id'],
                        'sic_code': sic_codes[0] if sic_codes else '',
                        'sic_label': cls['sic_label'],
                        'company_name': company_name,
                        'company_description': description,
                    })
                    state['global_id'] += 1
                    state['generated'] += 1
                    used_names.add(company_name.lower().strip())
                    if state['generated'] % CHECKPOINT_INTERVAL == 0:
                        n_rows = len(save())
                        elapsed = time.time() - start_time
                        done = state['generated'] + state['failed']
                        eta = timedelta(seconds=int(elapsed / done * (total_jobs - done))) if done else "?"
                        print(f"  [CHECKPOINT {n_rows} total rows] new {state['generated']}/{total_jobs} "
                              f"| failed {state['failed']} | ETA {eta}", flush=True)
                    return "ok"

            retry_count += 1
            result = call_llm(cls)
            if result == "no_cpc" or result is None:
                retry_count = max_retries
                continue
            if not result[0] or not result[1]:
                return "failed"
            company_name, description = result

    jobs = [cls for cls in classes_to_process for _ in range(to_generate[cls['sic_label']])]
    print(f"      Parallel mode: {workers} concurrent calls, {len(jobs)} rows to generate")
    print("=" * 60)
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        futures = [pool.submit(job, cls) for cls in jobs]
        for future in as_completed(futures):
            if future.result() != "ok":
                with lock:
                    state['failed'] += 1
    except KeyboardInterrupt:
        pool.shutdown(wait=False, cancel_futures=True)
        with lock:
            df = save()
        print(f"\nInterrupted - saved {len(df)} rows. Re-run the same command to continue.")
        return
    pool.shutdown()

    df = save()
    print(f"\n{'='*60}\nSUMMARY\n{'='*60}")
    print(f"New generated:         {state['generated']}")
    print(f"Duplicate retries:     {state['duplicates']}")
    print(f"Failed:                {state['failed']}  (re-run to fill the gaps)")
    print(f"Total time:            {timedelta(seconds=int(time.time() - start_time))}")
    print(f"Saved: {csv_path} ({len(df)} rows)")
    print("Rows per class:", sorted(df.groupby('sic_label').size().tolist()))
    print(f"\n{'='*60}\nDONE!\n{'='*60}")


def main():
    global CONDITION, OUTPUT_DIR, OUTPUT_CSV, CPC_DATA_PATH
    args = parse_args()
    CONDITION = args.condition
    cond = CONDITIONS[CONDITION]
    OUTPUT_DIR = cond["output_dir"]
    OUTPUT_CSV = os.path.join(OUTPUT_DIR, "synthetic_companies.csv")
    CPC_DATA_PATH = args.cpc_data

    print("=" * 60)
    print("Step 2: Generate Synthetic Company Profiles")
    print(f"Condition: {CONDITION} (CPC patents: {cond['use_cpc']}, SIC examples: {cond['use_sic_examples']})")
    print(f"Output: {OUTPUT_CSV}")
    print(f"Mode: {'APPEND' if APPEND_MODE else 'OVERWRITE'}")
    print(f"Target: {NUM_SYNTHETIC_PER_CLASS} examples per class")
    print(f"Model: {MODEL_NAME}")
    if cond["use_cpc"]:
        print(f"CPC Patents per generation: {NUM_CPC_PATENTS}")
    if TEST_MODE:
        print(f"*** TEST MODE: Processing only {TEST_NUM_CLASSES} classes ***")
    print("=" * 60)

    client = None
    if not args.dry_run:
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            print("\nError: OPENROUTER_API_KEY environment variable not set.")
            print("Please set it in your .env file: OPENROUTER_API_KEY=sk-or-v1-...")
            print("Or with: $env:OPENROUTER_API_KEY='your-api-key' (PowerShell)")
            return

        print(f"\nInitializing OpenRouter client...")
        client = OpenAI(
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
        )

    print(f"\n[1/5] Loading SIC-CPC mapping from: {MAPPING_JSON}")
    if not os.path.exists(MAPPING_JSON):
        print(f"Error: Mapping file not found: {MAPPING_JSON}")
        return
    mapping_data = load_json(MAPPING_JSON)
    all_classes = mapping_data['classes']
    underperforming = [c for c in all_classes if c.get('is_underperforming', False)]
    print(f"      Total classes: {len(all_classes)}, Underperforming: {len(underperforming)}")

    print(f"\n[2/5] Loading SIC source data from: {SIC_DATA_PATH}")
    if not os.path.exists(SIC_DATA_PATH):
        print(f"Error: SIC data not found: {SIC_DATA_PATH}")
        return
    sic_df = pd.read_parquet(SIC_DATA_PATH)
    print(f"      Loaded {len(sic_df)} SIC records")

    sic_index = build_sic_index(sic_df)

    underperforming = [
        c for c in underperforming
        if 0 < len(sic_index.get(c['sic_label_normalized'], [])) < REAL_CUTOFF
    ]
    print(f"      Augmented classes (0 < real < {REAL_CUTOFF}): {len(underperforming)}")

    cpc_df, cpc_index = None, {}
    if cond["use_cpc"]:
        print(f"\n[3/5] Loading CPC source data from: {CPC_DATA_PATH}")
        if not os.path.exists(CPC_DATA_PATH):
            print(f"Error: CPC data not found: {CPC_DATA_PATH}")
            return
        cpc_df = pd.read_parquet(CPC_DATA_PATH)
        print(f"      Loaded {len(cpc_df)} CPC records")

        target_cpc_codes = set()
        for cls in underperforming:
            target_cpc_codes.update(cls.get('cpc_codes', []))
        print(f"      Target CPC codes: {len(target_cpc_codes)}")

        cpc_index = build_cpc_index(cpc_df, target_cpc_codes)
    else:
        print(f"\n[3/5] Condition '{CONDITION}': CPC data not used")

    def sample_examples(sic_label_normalized, cpc_codes):
        sic_examples = (sample_sic_examples(sic_df, sic_index, sic_label_normalized, NUM_SIC_STYLE_EXAMPLES)
                        if cond["use_sic_examples"] else [])
        cpc_examples = (sample_cpc_examples(cpc_df, cpc_index, cpc_codes, NUM_CPC_PATENTS)
                        if cond["use_cpc"] else [])
        return sic_examples, cpc_examples

    if args.dry_run:
        cls = underperforming[0]
        sic_examples, cpc_examples = sample_examples(cls['sic_label_normalized'], cls.get('cpc_codes', []))
        print(f"\nDRY RUN - prompt for: {cls['sic_label']}\n" + "-" * 60)
        print(build_prompt(cls['sic_label'], sic_examples, cpc_examples))
        print("-" * 60)
        print(f"Classes that would be generated: {len(underperforming)} "
              f"(x {NUM_SYNTHETIC_PER_CLASS} = {len(underperforming) * NUM_SYNTHETIC_PER_CLASS} calls, "
              f"minus rows already in {OUTPUT_CSV})")
        return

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

    classes_to_process = underperforming
    if TEST_MODE:
        classes_to_process = classes_to_process[:TEST_NUM_CLASSES]
        print(f"      (Test mode: processing {len(classes_to_process)} classes)")

    to_generate = {}
    total_calls = 0
    for cls in classes_to_process:
        sic_label = cls['sic_label']
        existing = existing_counts.get(sic_label, 0)
        needed = max(0, NUM_SYNTHETIC_PER_CLASS - existing)
        to_generate[sic_label] = needed
        total_calls += needed

    MAX_RETRIES_FOR_DUPLICATE = 2

    print(f"\n[5/5] Generating synthetic companies...")
    print(f"      Total API calls needed: {total_calls}")
    if total_calls == 0:
        print("      All classes already have enough examples!")
        return

    if args.workers > 1:
        generate_parallel(client, classes_to_process, to_generate, sample_examples,
                          existing_df, global_id, csv_path, args.workers, MAX_RETRIES_FOR_DUPLICATE)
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

    used_names: Set[str] = set()
    if not existing_df.empty and 'company_name' in existing_df.columns:
        valid_names = existing_df['company_name'].dropna().str.lower().str.strip()
        used_names = set(valid_names)
        print(f"      Loaded {len(used_names)} existing company names to avoid duplicates")

    for i, cls in enumerate(classes_to_process, 1):
        sic_label = cls['sic_label']
        sic_label_normalized = cls['sic_label_normalized']
        sic_codes = cls.get('sic_codes', [])
        cpc_codes = cls.get('cpc_codes', [])
        num_to_generate = to_generate[sic_label]

        if num_to_generate == 0:
            print(f"\n[Class {i}/{len(classes_to_process)}] {sic_label[:40]}... - SKIPPED")
            continue

        print(f"\n[Class {i}/{len(classes_to_process)}]")
        print(f"  SIC Label: {sic_label[:60]}{'...' if len(sic_label) > 60 else ''}")
        print(f"  SIC codes: {sic_codes}, CPC codes: {cpc_codes}")
        print(f"  Existing: {existing_counts.get(sic_label, 0)}, To generate: {num_to_generate}")

        class_results = {
            'sic_label': sic_label,
            'synthetic_companies': []
        }

        for j in range(num_to_generate):
            call_start = time.time()
            current_call += 1

            print(f"  Generating {j+1}/{num_to_generate} (call {current_call}/{total_calls})...", end=" ", flush=True)

            sic_examples, cpc_examples = sample_examples(sic_label_normalized, cpc_codes)

            if cond["use_cpc"] and not cpc_examples:
                total_failed += 1
                print(f"SKIPPED (no CPC patents found)")
                continue

            prompt = build_prompt(sic_label, sic_examples, cpc_examples)

            response_text = generate_synthetic_company(client, prompt)
            call_duration = time.time() - call_start
            call_times.append(call_duration)

            if response_text:
                parsed = parse_json_response(response_text)
                company_name = parsed['company_name']
                description = parsed['description']

                if company_name and description:
                    retry_count = 0
                    similarity_type = check_name_similarity(company_name, used_names)
                    while similarity_type and retry_count < MAX_RETRIES_FOR_DUPLICATE:
                        retry_count += 1
                        total_duplicates += 1
                        print(f"DUPLICATE NAME '{company_name}', retrying ({retry_count}/{MAX_RETRIES_FOR_DUPLICATE})...", end=" ", flush=True)

                        sic_examples, cpc_examples = sample_examples(sic_label_normalized, cpc_codes)
                        if cond["use_cpc"] and not cpc_examples:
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

                    if not company_name or not description:
                        print(f"SKIPPED (failed to generate valid response)")
                        continue
                    similarity_type = check_name_similarity(company_name, used_names)
                    if similarity_type:
                        unique_name = f"{company_name} {global_id}"
                        print(f"MADE UNIQUE: '{company_name}' -> '{unique_name}'...", end=" ", flush=True)
                        company_name = unique_name

                    sic_code = sic_codes[0] if sic_codes else ''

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

                    hf_rows.append({
                        'id': global_id,
                        'sic_code': sic_code,
                        'sic_label': sic_label,
                        'company_name': company_name,
                        'company_description': description
                    })
                    global_id += 1
                    total_generated += 1

                    used_names.add(company_name.lower().strip())

                    if total_generated % CHECKPOINT_INTERVAL == 0:
                        os.makedirs(OUTPUT_DIR, exist_ok=True)
                        if APPEND_MODE and not existing_df.empty:
                            checkpoint_df = pd.concat([existing_df, pd.DataFrame(hf_rows)], ignore_index=True)
                        else:
                            checkpoint_df = pd.DataFrame(hf_rows)
                        checkpoint_df.to_csv(csv_path, index=False)
                        print(f"[CHECKPOINT SAVED: {len(checkpoint_df)} total rows]", end=" ", flush=True)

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

    total_elapsed = time.time() - start_time
    print(f"\n  Total time elapsed: {str(timedelta(seconds=int(total_elapsed)))}")

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"Classes processed:     {len(results)}")
    print(f"New generated:         {total_generated}")
    print(f"Duplicate retries:     {total_duplicates}")
    print(f"Failed:                {total_failed}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if APPEND_MODE and not existing_df.empty:
        new_df = pd.DataFrame(hf_rows)
        combined_df = pd.concat([existing_df, new_df], ignore_index=True)
        print(f"Combined:              {len(existing_df)} existing + {len(new_df)} new = {len(combined_df)} total")
    else:
        combined_df = pd.DataFrame(hf_rows)

    if not combined_df.empty:
        combined_df.to_csv(csv_path, index=False)
        print(f"Saved: {csv_path}")

        if hf_rows:
            print(f"\n{'='*60}")
            print("SAMPLE OUTPUT (first new generated company):")
            print(f"{'='*60}")
            print(f"ID: {hf_rows[0]['id']}")
            print(f"SIC Code: {hf_rows[0]['sic_code']}")
            print(f"SIC Label: {hf_rows[0]['sic_label'][:50]}...")
            print(f"Company Name: {hf_rows[0]['company_name']}")
            print(f"Description: {hf_rows[0]['company_description'][:300]}...")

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
