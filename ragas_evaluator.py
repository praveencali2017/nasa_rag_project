import math
import os

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper

# RAGAS imports
try:
    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.metrics import (
        Faithfulness,
        LLMContextPrecisionWithoutReference,
        ResponseRelevancy,
    )

    RAGAS_AVAILABLE = True
except ImportError:
    RAGAS_AVAILABLE = False

EVALUATOR_LLM_MODEL = "gpt-4.1-mini"
EVALUATOR_EMBEDDING_MODEL = "text-embedding-3-small"
# chat.py stores the key typed into the sidebar here; OPENAI_API_KEY is only its default.
API_KEY_ENV_VARS = ("CHROMA_OPENAI_API_KEY", "OPENAI_API_KEY")


def evaluate_response_quality(
    question: str, answer: str, contexts: list[str]
) -> dict[str, float | str]:
    """Evaluate response quality using RAGAS metrics

    Uses only reference-free metrics, since chat.py has no ground-truth answer:
    answer_relevancy (always), plus faithfulness and llm_context_precision_without_reference
    when contexts were retrieved. Returns {metric_name: score in [0, 1]}, or {"error": message}.
    Metrics that produce no score (e.g. faithfulness for an "I don't know" answer, which
    makes no claims) are omitted rather than returned as NaN.
    """
    if not RAGAS_AVAILABLE:
        return {"error": "RAGAS not available"}

    api_key = _openai_api_key()

    # TODO: Create evaluator LLM with model gpt-4.1-mini
    evaluator_llm = LangchainLLMWrapper(
        ChatOpenAI(model=EVALUATOR_LLM_MODEL, temperature=0, api_key=api_key)
    )
    # TODO: Create evaluator_embeddings with model text-embedding-3-small
    evaluator_embeddings = LangchainEmbeddingsWrapper(
        OpenAIEmbeddings(model=EVALUATOR_EMBEDDING_MODEL, api_key=api_key)
    )
    # TODO: Define an instance for each metric to evaluate
    metrics = [ResponseRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings)]
    if contexts:
        # Both judge the answer against the retrieved documents, so they need at least one.
        metrics += [
            Faithfulness(llm=evaluator_llm),
            LLMContextPrecisionWithoutReference(llm=evaluator_llm),
        ]
    # TODO: Evaluate the response using the metrics
    sample = SingleTurnSample(
        user_input=question, response=answer, retrieved_contexts=contexts
    )
    result = evaluate(
        EvaluationDataset(samples=[sample]),
        metrics=metrics,
        show_progress=False,
        # Surface API/parsing failures to chat.py (shown as "Evaluation failed: ...")
        # instead of letting RAGAS turn them into NaN scores.
        raise_exceptions=True,
    )
    # TODO: Return the evaluation results
    scores = _valid_scores(result.scores[0])
    if not scores:
        return {"error": "No metric produced a score for this response"}
    return scores


def _openai_api_key() -> str:
    """Return the OpenAI key chat.py made available, preferring the one typed in the sidebar."""
    for env_var in API_KEY_ENV_VARS:
        if api_key := os.getenv(env_var):
            return api_key
    raise RuntimeError(
        f"No OpenAI API key for evaluation: set one of {', '.join(API_KEY_ENV_VARS)}"
    )


def _valid_scores(raw_scores: dict) -> dict[str, float]:
    """Keep only real numeric scores; NaN or missing values would break the sidebar display."""
    return {
        name: float(score)
        for name, score in raw_scores.items()
        if isinstance(score, (int, float)) and not math.isnan(score)
    }
