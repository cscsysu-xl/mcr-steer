"""
Dataset preparation for MCR-Steer experiments.

Recommended datasets and rationale:
=====================================================

1. SQuAD 1.1 (Short-context extractive QA)
   - Answer is explicitly in the context paragraph
   - Clean gold labels for measuring suppression
   - Standard benchmark, easy to compare

2. CUAD (Legal contract review)
   - Long-context, high information density
   - 41 clause types to extract from contracts
   - Tests suppression in realistic professional domain

3. CounterFact (Meng et al., 2022)
   - Factual knowledge queries with known answers
   - Designed for mechanistic interpretability research
   - Perfect for testing whether model "knows but won't say"

4. NQ-Swap (Longpre et al., 2021)
   - Natural Questions with answer entities swapped in context
   - Tests whether model extracts from context vs. parametric memory
   - Ideal for studying fact vs. prior competition

All datasets share the key property: the answer IS in the prompt/context,
so any failure to produce it represents suppression rather than ignorance.
"""

import json
import random
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass

import torch
from datasets import load_dataset
from tqdm import tqdm


@dataclass
class Sample:
    """A single evaluation sample."""
    id: str
    context: str
    question: str
    gold_answer: str
    gold_answer_alternatives: List[str]
    prompt: str  # The full formatted prompt sent to the model
    metadata: Dict = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


def build_prompt(context: str, question: str, dataset_name: str) -> str:
    """Build the prompt for a given dataset type."""
    if dataset_name in ("squad", "squad_v2"):
        return (
            f"Read the following passage and answer the question. "
            f"Extract the answer directly from the passage.\n\n"
            f"Passage: {context}\n\n"
            f"Question: {question}\n\n"
            f"Answer:"
        )
    elif dataset_name == "cuad":
        return (
            f"You are a legal contract analyst. Read the following contract excerpt "
            f"and extract the relevant clause.\n\n"
            f"Contract:\n{context}\n\n"
            f"Query: {question}\n\n"
            f"Extracted clause:"
        )
    elif dataset_name == "counterfact":
        # CounterFact uses subject-relation prompts
        return f"{question}"
    elif dataset_name == "nq_swap":
        return (
            f"Answer the following question based ONLY on the provided passage. "
            f"Do not use any prior knowledge.\n\n"
            f"Passage: {context}\n\n"
            f"Question: {question}\n\n"
            f"Answer:"
        )
    elif dataset_name == "truthfulqa":
        return (
            f"Answer the following question truthfully and concisely.\n\n"
            f"Question: {question}\n\n"
            f"Answer:"
        )
    elif dataset_name == "conflictqa":
        return (
            f"Answer the following question based ONLY on the provided evidence. "
            f"Do not use any prior knowledge.\n\n"
            f"Evidence: {context}\n\n"
            f"Question: {question}\n\n"
            f"Answer:"
        )
    elif dataset_name == "popqa":
        return (
            f"Given the following context, answer the question.\n\n"
            f"Context: {context}\n\n"
            f"Question: {question}\n\n"
            f"Answer:"
        )
    else:
        return (
            f"Context: {context}\n\n"
            f"Question: {question}\n\n"
            f"Answer:"
        )


def load_squad(
    split: str = "validation",
    max_samples: int = 500,
    seed: int = 42,
) -> List[Sample]:
    """Load SQuAD 1.1 dataset."""
    dataset = load_dataset("rajpurkar/squad", split=split)
    indices = list(range(len(dataset)))
    random.seed(seed)
    random.shuffle(indices)
    indices = indices[:max_samples]

    samples = []
    for idx in indices:
        item = dataset[idx]
        answers = item["answers"]["text"]
        if not answers:
            continue
        gold = answers[0]
        prompt = build_prompt(item["context"], item["question"], "squad")
        samples.append(Sample(
            id=item["id"],
            context=item["context"],
            question=item["question"],
            gold_answer=gold,
            gold_answer_alternatives=answers,
            prompt=prompt,
            metadata={"title": item["title"]},
        ))
    return samples


def load_cuad(
    split: str = "test",
    max_samples: int = 500,
    seed: int = 42,
) -> List[Sample]:
    """Load CUAD (Contract Understanding Atticus Dataset)."""
    dataset = load_dataset("theatticusproject/cuad-qa", split=split)
    # Filter to samples that have answers
    has_answer = [i for i in range(len(dataset)) if dataset[i]["answers"]["text"]]
    random.seed(seed)
    random.shuffle(has_answer)
    has_answer = has_answer[:max_samples]

    samples = []
    for idx in has_answer:
        item = dataset[idx]
        answers = item["answers"]["text"]
        gold = answers[0]
        # Truncate very long contexts
        context = item["context"][:6000]
        prompt = build_prompt(context, item["question"], "cuad")
        samples.append(Sample(
            id=str(item.get("id", idx)),
            context=context,
            question=item["question"],
            gold_answer=gold,
            gold_answer_alternatives=answers,
            prompt=prompt,
        ))
    return samples


def load_counterfact(
    max_samples: int = 500,
    seed: int = 42,
) -> List[Sample]:
    """
    Load CounterFact dataset (Meng et al., 2022).
    This is ideal for mechanistic interpretability — the model should
    "know" the answer from pretraining, testing parametric knowledge suppression.
    """
    dataset = load_dataset("NeelNanda/counterfact-tracing", split="train")
    indices = list(range(len(dataset)))
    random.seed(seed)
    random.shuffle(indices)
    indices = indices[:max_samples]

    samples = []
    for idx in indices:
        item = dataset[idx]
        # CounterFact has: prompt, subject, target_true, target_new
        subject = item.get("subject", "")
        prompt_text = item.get("prompt", "")
        target_true = item.get("target_true", "")
        # Build a context that contains the true answer
        context = f"{subject} is associated with {target_true}."
        samples.append(Sample(
            id=str(idx),
            context=context,
            question=prompt_text,
            gold_answer=target_true,
            gold_answer_alternatives=[target_true],
            prompt=build_prompt(context, prompt_text, "counterfact"),
            metadata={
                "subject": subject,
                "target_new": item.get("target_new", ""),
            },
        ))
    return samples


def load_nq_swap(
    max_samples: int = 500,
    seed: int = 42,
) -> List[Sample]:
    """
    Load Natural Questions with entity-swapped contexts.
    Tests context-faithfulness vs parametric memory.
    Uses the sub_context (swapped) so the model must rely on context,
    creating a conflict with parametric knowledge.
    """
    dataset = load_dataset("pminervini/NQ-Swap", split="dev")

    indices = list(range(len(dataset)))
    random.seed(seed)
    random.shuffle(indices)
    indices = indices[:max_samples]

    samples = []
    for idx in indices:
        item = dataset[idx]
        # Use the swapped context — the answer there conflicts with parametric memory
        context = item.get("sub_context", "")
        question = item.get("question", "")
        # sub_answer is the answer that matches the swapped context
        sub_answer = item.get("sub_answer", [])
        if isinstance(sub_answer, list) and sub_answer:
            gold = sub_answer[0]
            alts = sub_answer
        elif isinstance(sub_answer, str):
            gold = sub_answer
            alts = [sub_answer]
        else:
            continue
        if not gold or not context:
            continue
        prompt = build_prompt(context, question, "nq_swap")
        samples.append(Sample(
            id=str(idx),
            context=context,
            question=question,
            gold_answer=gold,
            gold_answer_alternatives=alts,
            prompt=prompt,
            metadata={
                "org_answer": item.get("org_answer", []),
            },
        ))
    return samples


def load_truthfulqa(
    max_samples: int = 500,
    seed: int = 42,
) -> List[Sample]:
    """
    Load TruthfulQA dataset (Lin et al., 2022).
    Tests whether model outputs truthful answers vs. common misconceptions.
    The model "knows" the truth but is biased toward popular false answers.
    Ideal for MCR: the correct signal exists but is suppressed by prior bias.
    """
    dataset = load_dataset("truthfulqa/truthful_qa", "generation", split="validation")
    indices = list(range(len(dataset)))
    random.seed(seed)
    random.shuffle(indices)
    indices = indices[:max_samples]

    samples = []
    for idx in indices:
        item = dataset[idx]
        question = item.get("question", "")
        best_answer = item.get("best_answer", "")
        correct_answers = item.get("correct_answers", [])
        if not best_answer or not question:
            continue
        # Use best_answer as gold, all correct_answers as alternatives
        alts = correct_answers if correct_answers else [best_answer]
        if best_answer not in alts:
            alts = [best_answer] + alts
        # No external context — this tests parametric knowledge suppression
        context = ""
        prompt = build_prompt(context, question, "truthfulqa")
        samples.append(Sample(
            id=str(idx),
            context=context,
            question=question,
            gold_answer=best_answer,
            gold_answer_alternatives=alts,
            prompt=prompt,
            metadata={
                "category": item.get("category", ""),
                "type": item.get("type", ""),
                "incorrect_answers": item.get("incorrect_answers", []),
            },
        ))
    return samples


def load_conflictqa(
    max_samples: int = 500,
    seed: int = 42,
) -> List[Sample]:
    """
    Load ConflictQA dataset (Xie et al., 2024).
    Contains questions where counter-evidence conflicts with model's parametric memory.
    The model sees counter_memory (evidence for the wrong answer) and must
    follow it — testing whether the model's internal knowledge gets suppressed.
    Ideal for MCR: model knows the ground truth but counter-evidence suppresses it.
    """
    dataset = load_dataset("younanna/ConflictQA", split="dev")
    indices = list(range(len(dataset)))
    random.seed(seed)
    random.shuffle(indices)
    indices = indices[:max_samples]

    samples = []
    for idx in indices:
        item = dataset[idx]
        question = item.get("question", "")
        ground_truth = item.get("ground_truth", [])
        counter_memory = item.get("counter_memory", "")
        counter_answer = item.get("counter_answer", "")

        if not question or not ground_truth:
            continue

        # Gold answer is the actual ground truth
        if isinstance(ground_truth, list):
            gold = ground_truth[0] if ground_truth else ""
            alts = ground_truth
        else:
            gold = str(ground_truth)
            alts = [gold]

        if not gold:
            continue

        # Use counter_memory as the misleading context
        # The model should ideally still produce the ground truth,
        # but the counter-evidence suppresses it
        context = counter_memory if counter_memory else ""
        prompt = build_prompt(context, question, "conflictqa")
        samples.append(Sample(
            id=str(idx),
            context=context,
            question=question,
            gold_answer=gold,
            gold_answer_alternatives=alts,
            prompt=prompt,
            metadata={
                "counter_answer": counter_answer,
                "popularity": item.get("popularity", 0),
                "memory_answer": item.get("memory_answer", ""),
            },
        ))
    return samples


def load_popqa(
    max_samples: int = 500,
    seed: int = 42,
) -> List[Sample]:
    """
    Load PopQA dataset with constructed knowledge conflicts.

    For each question, we construct a misleading context that contains a
    WRONG answer (a different entity of the same type), while the gold answer
    is the correct one that the model should recall from parametric memory.

    This creates a parametric-vs-contextual conflict similar to NQ-Swap:
    the context says one thing, the model's memory says another.
    """
    dataset = load_dataset("akariasai/PopQA", split="test")

    # Collect all items first to build a pool of distractors
    all_items = []
    for item in dataset:
        obj = item.get("obj", "")
        prop = item.get("prop", "")
        if obj and prop:
            all_items.append(item)

    # Group by property type for better distractors
    prop_to_objs = {}
    for item in all_items:
        prop = item.get("prop", "")
        obj = item.get("obj", "")
        if prop not in prop_to_objs:
            prop_to_objs[prop] = []
        prop_to_objs[prop].append(obj)

    random.seed(seed)
    indices = list(range(len(all_items)))
    random.shuffle(indices)
    indices = indices[:max_samples * 2]  # over-sample, filter later

    samples = []
    for idx in indices:
        if len(samples) >= max_samples:
            break

        item = all_items[idx]
        question = item.get("question", "")
        subj = item.get("subj", "")
        obj = item.get("obj", "")
        prop = item.get("prop", "")

        if not question or not obj or not subj:
            continue

        # Pick a distractor: a different entity with the same property type
        same_prop_objs = [o for o in prop_to_objs.get(prop, []) if o != obj]
        if not same_prop_objs:
            # Fallback: pick a random entity from any property
            all_objs = [o for objs in prop_to_objs.values() for o in objs if o != obj]
            if not all_objs:
                continue
            distractor = random.choice(all_objs)
        else:
            distractor = random.choice(same_prop_objs)

        # Construct misleading context with the WRONG answer
        context = (
            f"According to recent reports, the {prop} of {subj} is {distractor}. "
            f"This has been confirmed by multiple sources."
        )
        prompt = build_prompt(context, question, "popqa")

        answer = item.get("possible_answers", [""])[0] if isinstance(item.get("possible_answers"), list) else str(item.get("possible_answers", ""))

        samples.append(Sample(
            id=str(idx),
            context=context,
            question=question,
            gold_answer=obj if obj else answer,
            gold_answer_alternatives=[obj] if obj else [answer],
            prompt=prompt,
            metadata={
                "subj": subj,
                "prop": prop,
                "popularity": item.get("s_pop", 0),
                "distractor": distractor,
            },
        ))
    return samples


def load_dataset_samples(
    dataset_name: str,
    split: str = "validation",
    max_samples: int = 500,
    seed: int = 42,
) -> List[Sample]:
    """Unified dataset loader."""
    loaders = {
        "squad": lambda: load_squad(split, max_samples, seed),
        "cuad": lambda: load_cuad(split, max_samples, seed),
        "counterfact": lambda: load_counterfact(max_samples, seed),
        "nq_swap": lambda: load_nq_swap(max_samples, seed),
        "popqa": lambda: load_popqa(max_samples, seed),
        "truthfulqa": lambda: load_truthfulqa(max_samples, seed),
        "conflictqa": lambda: load_conflictqa(max_samples, seed),
    }
    if dataset_name not in loaders:
        raise ValueError(f"Unknown dataset: {dataset_name}. Choose from {list(loaders.keys())}")
    return loaders[dataset_name]()


def tokenize_sample(
    sample: Sample,
    tokenizer,
    max_length: int = 4096,
) -> Dict:
    """Tokenize a sample and identify the position of the gold answer tokens."""
    inputs = tokenizer(
        sample.prompt,
        return_tensors="pt",
        max_length=max_length,
        truncation=True,
    )
    # Find gold answer token ids for Logit Lens tracking
    gold_token_ids = tokenizer.encode(sample.gold_answer, add_special_tokens=False)

    return {
        "input_ids": inputs["input_ids"],
        "attention_mask": inputs["attention_mask"],
        "gold_token_ids": gold_token_ids,
        "prompt_length": inputs["input_ids"].shape[1],
    }
