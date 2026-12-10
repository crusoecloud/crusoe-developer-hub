"""The row schema every dataset converts to, and the label contracts it admits.

One row shape means one data path: `core.write_jsonl` -> parquet -> the reward. What differs
between tasks is the LABEL, so the label is where this file branches — by declared contract,
not by dataset name. A grader still never branches per dataset; it branches per contract, and
the recipe's `reward.kind` names which one it is scoring.

    input             list[{role, content}] — messages, not a formatted string; the driver
                      applies the chat template
    label             JSON string. Its shape is the task's contract; see LABEL_CONTRACTS
    source            dataset name ("lcb_v6", "apps", "taco", "if_multi")
    difficulty        normalised bucket: easy | mid | hard | unknown   (code tasks only)
    difficulty_raw    whatever upstream called it, kept for auditing   (code tasks only)
    difficulty_level  ordinal for sorting / curriculum ramps           (code tasks only)

Datasets may append extra fields after the base ones; `make_row` preserves that order — see
the BYTE CONTRACT note in core.py for why key order is not cosmetic.

THE CODE FINGERPRINTS DO NOT MOVE. Builds are md5 over the written bytes, so a change here
that reordered or added a key on a code row would invalidate every recorded hash. `make_row`
emits the same six keys in the same order when `difficulty` is passed; only a source that
omits it gets the shorter row.
"""

DIFFICULTY_BUCKETS = ("easy", "mid", "hard", "unknown")

# Ordinal level for sorting / curriculum ramps (unknown is off-scale -> -1).
DIFFICULTY_LEVEL = {"easy": 0, "mid": 1, "hard": 2, "unknown": -1}

#: Every row has these. `label`'s SHAPE is the task's contract — see LABEL_CONTRACTS.
CORE_FIELDS = ("input", "label", "source")
#: Difficulty is a CODE-task property: these corpora bucket by it and ramp curricula on it.
#: A task with no notion of difficulty omits all three rather than padding them "unknown",
#: which would sort as a real bucket.
CODE_FIELDS = ("difficulty", "difficulty_raw", "difficulty_level")
BASE_FIELDS = CORE_FIELDS + CODE_FIELDS

#: label shape -> (discriminator key, human name). A label must match exactly one. Order is
#: only for deterministic error messages.
#:
#: WHY A TABLE. The schema was written for one task (run code against test cases), so `label`
#: was required to carry inputs/outputs. HumanEval already needed an exemption, spelled as a
#: bare `"humaneval_test" not in io` special case; instruction following would have made that
#: two. A grader still never branches per DATASET — it branches per contract, and the recipe's
#: `reward.kind` names which one it is scoring.
LABEL_CONTRACTS = (
    ("inputs", "stdin/stdout test cases (APPS-shaped)"),
    ("humaneval_test", "HumanEval assertion harness"),
    ("instruction_ids", "verifiable instruction-following constraints (IFEval/IFBench)"),
    ("guess_number_target", "the integer a guess_number episode is searching for"),
    ("final_answer", "one exact final answer (GSM8K)"),
)


def label_contract(decoded):
    """Which contract this decoded label declares, or None if it declares none."""
    for key, name in LABEL_CONTRACTS:
        if key in decoded:
            return key, name
    return None


def _validate_label(decoded):
    """Check a decoded label against whichever contract it declares."""
    contract = label_contract(decoded)
    if contract is None:
        known = ", ".join(f"{k} ({n})" for k, n in LABEL_CONTRACTS)
        return [f"label matches no known contract — expected one of: {known}. A label that "
                "declares nothing is unscoreable, and would grade every response as failed."]
    key, _ = contract
    if key == "inputs":
        if not decoded.get("inputs") or not decoded.get("outputs"):
            return ["label has no inputs/outputs — problem is unscoreable"]
        if len(decoded["inputs"]) != len(decoded["outputs"]):
            return [f"label inputs/outputs length mismatch: "
                    f"{len(decoded['inputs'])} vs {len(decoded['outputs'])}"]
    elif key == "final_answer":
        # Empty, not merely absent: a row whose answer did not survive the build grades every
        # response wrong and reads as a model that cannot do arithmetic. The test is on the
        # STRIPPED STRING and never on truthiness — `0` is a legitimate answer.
        if not str(decoded.get("final_answer") if decoded.get("final_answer") is not None
                   else "").strip():
            return ["label has an empty final_answer — problem is unscoreable"]
    elif key == "instruction_ids":
        ids = decoded.get("instruction_ids")
        if not isinstance(ids, list) or not ids:
            return ["label instruction_ids must be a non-empty list"]
        kwargs = decoded.get("kwargs")
        if not isinstance(kwargs, list) or len(kwargs) != len(ids):
            return [f"label kwargs must be a list the same length as instruction_ids "
                    f"({len(ids)}); the checkers zip them strictly"]
        if not decoded.get("registry"):
            return ["label needs `registry`: which checker set grades these ids. Guessing it "
                    "is silent — an unknown id scores False and the reward is all(...), so a "
                    "mismatched registry makes rows unsatisfiable by any output."]
    elif key == "guess_number_target":
        target = decoded.get("guess_number_target")
        if not isinstance(target, int) or isinstance(target, bool):
            return [f"guess_number_target must be an int, got {type(target).__name__}"]
        lo, hi = decoded.get("lower_bound"), decoded.get("upper_bound")
        if not isinstance(lo, int) or not isinstance(hi, int) or not lo <= target < hi:
            return [f"guess_number_target {target} is outside its declared bounds "
                    f"[{lo}, {hi}) — the episode would be unwinnable"]
    return []

# Shared by every dataset so prompts are templated identically. Changing it changes every
# build fingerprint.
SYSTEM_PROMPT = (
    "You are an expert competitive programmer. "
    "OUTPUT RULES — follow exactly:\n"
    "- Your ENTIRE response must be one Python code block.\n"
    "- Wrap it in ```python ... ``` fences.\n"
    "- Write NO explanations, NO reasoning, NO prose — only code inside the fence.\n"
    "- The code must read from stdin and write to stdout "
    "(unless a function signature is given, in which case complete it)."
)


def build_messages(question, starter_code=""):
    """Return the message list for a problem. Identical wording across all datasets."""
    starter = (starter_code or "").strip()
    user = question + (f"\n\nComplete the following starter code:\n{starter}" if starter else "")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def make_row(*, input, label, source, difficulty=None, difficulty_raw=None, **extra):
    """Assemble a canonical row. Key order is fixed: core fields, difficulty when the task
    has one, then extras as given.

    `difficulty` defaults to None so a non-code task can omit it. A source that PASSES it
    still gets exactly the six keys in the order the recorded fingerprints were taken over —
    builds are md5 over the written bytes, so the default must never reorder them.
    """
    row = {
        "input": input,
        "label": label,
        "source": source,
    }
    if difficulty is not None:
        row["difficulty"] = difficulty
        row["difficulty_raw"] = difficulty_raw
        row["difficulty_level"] = DIFFICULTY_LEVEL.get(difficulty, -1)
    row.update(extra)
    return row


def validate_row(row):
    """Return a list of schema violations; empty means the row is well formed."""
    import json

    problems = []
    for field in CORE_FIELDS:
        if field not in row:
            problems.append(f"missing field {field!r}")
    if problems:
        return problems

    msgs = row["input"]
    if not isinstance(msgs, list) or not msgs:
        problems.append("input must be a non-empty list of messages")
    else:
        for i, m in enumerate(msgs):
            if not isinstance(m, dict) or "role" not in m or "content" not in m:
                problems.append(f"input[{i}] must be a dict with role and content")

    if not isinstance(row["label"], str):
        problems.append("label must be a JSON string, not a parsed object")
    else:
        try:
            io = json.loads(row["label"])
        except (json.JSONDecodeError, ValueError) as e:
            problems.append(f"label is not valid JSON: {e}")
        else:
            if not isinstance(io, dict):
                problems.append("label must decode to an object")
            else:
                problems += _validate_label(io)

    # Difficulty is a code-task field. Absent is fine; present must be coherent, and
    # PARTIALLY present is a bug — a row carrying `difficulty` but no `difficulty_level`
    # would sort as easy.
    present = [f for f in CODE_FIELDS if f in row]
    if present and len(present) != len(CODE_FIELDS):
        problems.append(
            f"partial difficulty fields {present}: a code row needs all of {list(CODE_FIELDS)}")
    elif present:
        if row["difficulty"] not in DIFFICULTY_BUCKETS:
            problems.append(f"difficulty {row['difficulty']!r} not in {DIFFICULTY_BUCKETS}")
        if row["difficulty_level"] != DIFFICULTY_LEVEL.get(row["difficulty"], -1):
            problems.append("difficulty_level disagrees with difficulty")
    return problems
