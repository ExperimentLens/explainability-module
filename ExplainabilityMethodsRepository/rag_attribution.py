import random
import re
from typing import Any, Dict, List, Optional, Tuple

from llmSHAP.data_handler import DataHandler
from llmSHAP.generation import Generation
from llmSHAP.prompt_codec import BasicPromptCodec, PromptCodec
from llmSHAP.attribution_methods.shapley_attribution import ShapleyAttribution
from llmSHAP.attribution_methods.coalition_sampler import CoalitionSampler, FullEnumerationSampler

from ExplainabilityMethodsRepository.ollama_interface import OllamaInterface

# The system prompt when the template doesn't carry one (see _split_system).
SYSTEM_MESSAGE = "You are a grounded QA assistant."
_SYSTEM_PREFIX = "system: "
_USER_SEPARATOR = "\n\nuser: "
QUESTION_KEY = "question"
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

# Exact Shapley values need every subset of the documents: 2^n model calls. Up to EXACT_MAX_PLAYERS
# that stays small (32 calls); above it the values are estimated within SAMPLED_CALL_BUDGET calls.
# vis-api mirrors these numbers to estimate run time (TraceAttributionService.expectedCalls).
EXACT_MAX_PLAYERS = 5
SAMPLED_CALL_BUDGET = 48


class PermutationSampler(CoalitionSampler):
    """Monte Carlo Shapley: the same random orderings for every player, where a player's coalition
    in an ordering is the players before it. Averaging its marginal contributions over the orderings
    is an unbiased estimate of its Shapley value. Because every player draws its coalitions from the
    same orderings, they are prefixes of those orderings, and llmSHAP's output cache turns
    `permutations` orderings into at most permutations * (n - 1) + 2 model calls."""

    def __init__(self, keys: List[Any], permutations: int, seed: int = 0):
        rng = random.Random(seed)
        self.orders = []
        for _ in range(permutations):
            order = list(keys)
            rng.shuffle(order)
            self.orders.append(order)
        self.weight = 1.0 / permutations

    def __call__(self, feature, keys):
        for order in self.orders:
            yield set(order[: order.index(feature)]), self.weight


def permutations_for(players: int) -> int:
    """Orderings that fit SAMPLED_CALL_BUDGET: each costs n - 1 calls beyond the shared empty and full ones."""
    return max(2, (SAMPLED_CALL_BUDGET - 2) // max(1, players - 1))


def choose_sampler(keys: List[Any]) -> Tuple[CoalitionSampler, Optional[str]]:
    """Exact enumeration for few players; shared random orderings otherwise. The note says which."""
    n = len(keys)
    if n <= EXACT_MAX_PLAYERS:
        return FullEnumerationSampler(n), None
    m = permutations_for(n)
    note = (
        f"Estimated from {m} random orderings of the {n} documents "
        f"(about {m * (n - 1) + 2} model calls instead of {2 ** n}), so documents with close scores may swap places."
    )
    return PermutationSampler(keys, m), note


def _normalize(text: str) -> str:
    return " ".join((text or "").lower().strip().split())


def _token_similarity(a: str, b: str) -> float:
    a_tokens = set(_normalize(a).split())
    b_tokens = set(_normalize(b).split())
    if not a_tokens or not b_tokens:
        return 0.0
    overlap = len(a_tokens & b_tokens)
    precision = overlap / len(a_tokens)
    recall = overlap / len(b_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def chunk_label(index: int, source: str) -> str:
    return f"chunk_{index} ({source})"


def _format_context(chunks: List[str], sources: List[str]) -> str:
    return "\n\n".join(
        f"[{i}] source={source}\n{chunk}"
        for i, (chunk, source) in enumerate(zip(chunks, sources), start=1)
    )


def _split_system(prompt_template: str) -> Tuple[Optional[str], str]:
    """A template may carry the traced call's own system prompt in the SDK's flattened form,
    "system: <system prompt>\n\nuser: <template>" (vis-api builds it so from a trace; the proto
    has no field for it). Returns (system prompt or None, template without it)."""
    if prompt_template.startswith(_SYSTEM_PREFIX) and _USER_SEPARATOR in prompt_template:
        system, template = prompt_template[len(_SYSTEM_PREFIX):].split(_USER_SEPARATOR, 1)
        return system, template
    return None, prompt_template


def _instruction_from_template(prompt_template: str) -> str:
    # The template escapes literal braces for str.format; the instruction is used as plain text.
    return prompt_template.split("\n\nContext:")[0].replace("{{", "{").replace("}}", "}")


def _render_prompt(prompt_template: str, chunks: List[str], sources: List[str], question: str) -> str:
    context = _format_context(chunks, sources)
    return prompt_template.format(context=context, question=question)


def explain_chunks(
    question: str,
    retrieved_chunks: List[str],
    retrieved_sources: List[str],
    prompt_template: str,
    model_name: str,
    temperature: float,
    max_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    data = {
        chunk_label(i, source): chunk
        for i, (chunk, source) in enumerate(zip(retrieved_chunks, retrieved_sources))
    }
    system, prompt_template = _split_system(prompt_template)
    instruction = _instruction_from_template(prompt_template)
    codec = BasicPromptCodec(
        system=(f"{system}\n\n" if system else "") + instruction + "\n\nQuestion: " + question
    )
    handler = DataHandler(data)
    model = OllamaInterface(model_name=model_name, temperature=temperature, max_tokens=max_tokens)

    sampler, sampling = choose_sampler(handler.get_keys(exclude_permanent_keys=True))
    result = ShapleyAttribution(
        model=model,
        data_handler=handler,
        prompt_codec=codec,
        sampler=sampler,
        use_cache=True,
        num_threads=8,
    ).attribution()

    return {
        "sampling": sampling,
        "output": result.output,
        "attribution": result.attribution,
        "heatmap": result.render(),
    }


def counterfactual_check(
    question: str,
    retrieved_chunks: List[str],
    retrieved_sources: List[str],
    prompt_template: str,
    model_name: str,
    temperature: float,
    top_chunk_index: int,
    max_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    system, prompt_template = _split_system(prompt_template)
    model = OllamaInterface(model_name=model_name, temperature=temperature, max_tokens=max_tokens)

    original_prompt = _render_prompt(prompt_template, retrieved_chunks, retrieved_sources, question)

    cf_chunks = [c for i, c in enumerate(retrieved_chunks) if i != top_chunk_index]
    cf_sources = [s for i, s in enumerate(retrieved_sources) if i != top_chunk_index]
    counterfactual_prompt = _render_prompt(prompt_template, cf_chunks, cf_sources, question)

    def _ask(user_content: str) -> str:
        return model.generate(
            [
                {"role": "system", "content": system or SYSTEM_MESSAGE},
                {"role": "user", "content": user_content},
            ]
        )

    original_answer = _ask(original_prompt)
    counterfactual_answer = _ask(counterfactual_prompt)

    changed = _normalize(original_answer) != _normalize(counterfactual_answer)
    similarity_score = _token_similarity(original_answer, counterfactual_answer)

    return {
        "original_answer": original_answer,
        "counterfactual_answer": counterfactual_answer,
        "changed": changed,
        "similarity_score": similarity_score,
    }


def _split_sentences(text: str) -> List[str]:
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(text.strip()) if s.strip()]


class SentenceCodec(PromptCodec):
    """Feeds the reconstructed sentence selection as a single user message (no
    separate system prompt) - the instruction itself is one of the attributable
    sentences here, unlike the chunk-level BasicPromptCodec where it's fixed."""

    def build_prompt(self, data_handler: DataHandler, indexes) -> Any:
        text = data_handler.to_string(indexes, mask=False, exclude_permanent_keys=False)
        return [{"role": "user", "content": text}]

    def parse_generation(self, model_output: str) -> Generation:
        return Generation(output=model_output)


def explain_sentences(
    question: str,
    retrieved_chunks: List[str],
    retrieved_sources: List[str],
    prompt_template: str,
    model_name: str,
    temperature: float,
    max_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    """Sentence-level Shapley attribution: every sentence in the instruction and in each
    retrieved chunk is its own feature; the question is pinned via permanent_keys (always
    present, never masked/scored) since its necessity isn't in question."""
    _, prompt_template = _split_system(prompt_template)
    instruction = _instruction_from_template(prompt_template)

    data: Dict[str, str] = {}
    # chunk_index is None for instruction/question sentences (no originating chunk to edit).
    origin: Dict[str, Tuple[Optional[int], str]] = {}

    for j, sentence in enumerate(_split_sentences(instruction)):
        key = f"instruction s{j}"
        data[key] = sentence
        origin[key] = (None, "instruction")

    for i, (chunk, source) in enumerate(zip(retrieved_chunks, retrieved_sources)):
        for j, sentence in enumerate(_split_sentences(chunk)):
            key = f"{chunk_label(i, source)} s{j}"
            data[key] = sentence
            origin[key] = (i, source)

    data[QUESTION_KEY] = question
    origin[QUESTION_KEY] = (None, "question")

    handler = DataHandler(data, permanent_keys={QUESTION_KEY})
    model = OllamaInterface(model_name=model_name, temperature=temperature, max_tokens=max_tokens)

    sampler, sampling = choose_sampler(handler.get_keys(exclude_permanent_keys=True))
    result = ShapleyAttribution(
        model=model,
        data_handler=handler,
        prompt_codec=SentenceCodec(),
        sampler=sampler,
        use_cache=True,
        num_threads=8,
    ).attribution()

    return {
        "sampling": sampling,
        "output": result.output,
        "attribution": result.attribution,
        "heatmap": result.render(),
        "origin": origin,
    }


def counterfactual_check_sentence(
    question: str,
    retrieved_chunks: List[str],
    retrieved_sources: List[str],
    prompt_template: str,
    model_name: str,
    temperature: float,
    top_key: str,
    origin: Dict[str, Tuple[Optional[int], str]],
    max_tokens: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """Counterfactual for the top-attributed sentence: strip just that sentence out of its
    originating chunk (or the instruction) and re-render. Returns None for the pinned
    question key - it can't be meaningfully removed and still ask something coherent."""
    chunk_index, place = origin.get(top_key, (None, None))
    if place == "question":
        return None

    system, prompt_template = _split_system(prompt_template)
    model = OllamaInterface(model_name=model_name, temperature=temperature, max_tokens=max_tokens)
    original_prompt = _render_prompt(prompt_template, retrieved_chunks, retrieved_sources, question)

    if place == "instruction":
        instruction = _instruction_from_template(prompt_template)
        sentence_index = int(top_key.rsplit("s", 1)[1])
        remaining = [
            s for j, s in enumerate(_split_sentences(instruction)) if j != sentence_index
        ]
        modified_template = " ".join(remaining) + "\n\nContext:\n{context}\n\nQuestion: {question}"
        counterfactual_prompt = _render_prompt(
            modified_template, retrieved_chunks, retrieved_sources, question
        )
    else:
        sentence_index = int(top_key.rsplit("s", 1)[1])
        modified_chunks = list(retrieved_chunks)
        remaining = [
            s
            for j, s in enumerate(_split_sentences(modified_chunks[chunk_index]))
            if j != sentence_index
        ]
        modified_chunks[chunk_index] = " ".join(remaining)
        counterfactual_prompt = _render_prompt(
            prompt_template, modified_chunks, retrieved_sources, question
        )

    def _ask(user_content: str) -> str:
        return model.generate(
            [
                {"role": "system", "content": system or SYSTEM_MESSAGE},
                {"role": "user", "content": user_content},
            ]
        )

    original_answer = _ask(original_prompt)
    counterfactual_answer = _ask(counterfactual_prompt)

    changed = _normalize(original_answer) != _normalize(counterfactual_answer)
    similarity_score = _token_similarity(original_answer, counterfactual_answer)

    return {
        "original_answer": original_answer,
        "counterfactual_answer": counterfactual_answer,
        "changed": changed,
        "similarity_score": similarity_score,
    }
