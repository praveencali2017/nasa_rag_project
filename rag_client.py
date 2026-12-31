import os
import warnings
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.models.Collection import Collection
from chromadb.config import Settings
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

# Every client in this process must share identical settings: Chroma refuses to open
# the same path twice with different settings.
CHROMA_SETTINGS = Settings(anonymized_telemetry=False)
CHROMA_DIR_PREFIX = "chroma"
NO_MISSION_FILTER_VALUES = {"", "all", "all missions"}
# Caps how much of a single chunk reaches the LLM prompt.
MAX_DOCUMENT_CHARS = 2000
ERROR_PREVIEW_CHARS = 50
# chat.py stores the key typed into the sidebar here; OPENAI_API_KEY is only its default.
API_KEY_ENV_VARS = ("CHROMA_OPENAI_API_KEY", "OPENAI_API_KEY")


def discover_chroma_backends() -> dict[str, dict[str, Any]]:
    """Discover available ChromaDB backends in the project directory"""
    backends = {}
    current_dir = Path(".")

    # Look for ChromaDB directories
    # TODO: Create list of directories that match specific criteria (directory type and name pattern)
    chroma_dirs = sorted(
        path
        for path in current_dir.iterdir()
        if path.is_dir() and path.name.startswith(CHROMA_DIR_PREFIX)
    )

    # TODO: Loop through each discovered directory
    for chroma_dir in chroma_dirs:
        # TODO: Wrap connection attempt in try-except block for error handling
        try:
            # TODO: Initialize database client with directory path and configuration settings
            client = chromadb.PersistentClient(
                path=str(chroma_dir), settings=CHROMA_SETTINGS
            )

            # TODO: Retrieve list of available collections from the database
            collections = client.list_collections()

            # TODO: Loop through each collection found
            for collection in collections:
                # TODO: Create unique identifier key combining directory and collection names
                backend_key = f"{chroma_dir.name}/{collection.name}"
                # TODO: Build information dictionary containing:
                document_count = _count_documents(collection)
                backend_info = {
                    # TODO: Store directory path as string
                    "directory": str(chroma_dir),
                    # TODO: Store collection name
                    "collection_name": collection.name,
                    # TODO: Create user-friendly display name
                    "display_name": (
                        f"{collection.name} ({chroma_dir.name}, "
                        f"{document_count if document_count is not None else '?'} docs)"
                    ),
                    # TODO: Get document count with fallback for unsupported operations
                    "document_count": document_count,
                }
                # TODO: Add collection information to backends dictionary
                backends[backend_key] = backend_info

        # TODO: Handle connection or access errors gracefully
        except Exception as error:  # noqa: BLE001 - any backend failure becomes a visible fallback entry
            # TODO: Create fallback entry for inaccessible directories
            # TODO: Include error information in display name with truncation
            # TODO: Set appropriate fallback values for missing information
            backends[f"{chroma_dir.name}/<error>"] = {
                "directory": str(chroma_dir),
                "collection_name": "",
                "display_name": f"{chroma_dir.name} (error: {_truncate(str(error), ERROR_PREVIEW_CHARS)})",
                "document_count": None,
            }

    # TODO: Return complete backends dictionary with all discovered collections
    return backends


def initialize_rag_system(
    chroma_dir: str, collection_name: str
) -> tuple[Collection, bool, str | None]:
    """Initialize the RAG system with specified backend (cached for performance)

    Returns (collection, success, error) to match chat.py's contract. Failures raise,
    and chat.py converts them into (None, False, message).
    """

    # TODO: Create a chomadb persistentclient
    client = chromadb.PersistentClient(path=chroma_dir, settings=CHROMA_SETTINGS)
    # TODO: Return the collection with the collection_name
    stored_collection = client.get_collection(name=collection_name)
    # Attach the query embedding function explicitly rather than letting Chroma rebuild it
    # from the persisted env var *name*: that name depends on the build environment
    # (Chroma prefers OPENAI_API_KEY when set), while chat.py provides the key as
    # CHROMA_OPENAI_API_KEY. Chroma accepts any function here, so the model must come
    # from the collection's own config to match the document embeddings.
    with warnings.catch_warnings():
        # Not persisting the key is exactly what we want for a query-only function.
        warnings.filterwarnings(
            "ignore", message="Direct api_key configuration will not be persisted"
        )
        query_embedding_function = OpenAIEmbeddingFunction(
            api_key=_openai_api_key(),
            model_name=_stored_openai_model(stored_collection),
        )
    collection = client.get_collection(
        name=collection_name, embedding_function=query_embedding_function
    )
    return collection, True, None


def retrieve_documents(
    collection: Collection,
    query: str,
    n_results: int = 3,
    mission_filter: str | None = None,
) -> dict | None:
    """Retrieve relevant documents from ChromaDB with optional filtering"""

    # TODO: Initialize filter variable to None (represents no filtering)
    where_filter = None

    # TODO: Check if filter parameter exists and is not set to "all" or equivalent
    if (
        mission_filter
        and mission_filter.strip().lower() not in NO_MISSION_FILTER_VALUES
    ):
        # TODO: If filter conditions are met, create filter dictionary with appropriate field-value pairs
        # Stored missions are snake_case ("apollo_11"), so accept display forms like "Apollo 11".
        where_filter = {"mission": mission_filter.strip().lower().replace(" ", "_")}

    # TODO: Execute database query with the following parameters:
    results = collection.query(
        # TODO: Pass search query in the required format
        query_texts=[query],
        # TODO: Set maximum number of results to return
        n_results=n_results,
        # TODO: Apply conditional filter (None for no filtering, dictionary for specific filtering)
        where=where_filter,
    )

    # TODO: Return query results to caller
    return results


def format_context(documents: list[str], metadatas: list[dict]) -> str:
    """Format retrieved documents into context"""
    if not documents:
        return ""

    # TODO: Initialize list with header text for context section
    context_parts = ["Retrieved NASA mission documents:", ""]

    # TODO: Loop through paired documents and their metadata using enumeration
    for index, (document, metadata) in enumerate(zip(documents, metadatas), start=1):
        metadata = metadata or {}
        # TODO: Extract mission information from metadata with fallback value
        mission = metadata.get("mission", "unknown")
        # TODO: Clean up mission name formatting (replace underscores, capitalize)
        mission = _humanize(mission)
        # TODO: Extract source information from metadata with fallback value
        source = metadata.get("source", "unknown source")
        # TODO: Extract category information from metadata with fallback value
        category = metadata.get("document_category", "general")
        # TODO: Clean up category name formatting (replace underscores, capitalize)
        category = _humanize(category)

        # TODO: Create formatted source header with index number and extracted information
        source_header = f"[Source {index}] Mission: {mission} | Source: {source} | Category: {category}"
        # TODO: Add source header to context parts list
        context_parts.append(source_header)

        # TODO: Check document length and truncate if necessary
        # TODO: Add truncated or full document content to context parts list
        context_parts.append(_truncate(document, MAX_DOCUMENT_CHARS))
        context_parts.append("")

    # TODO: Join all context parts with newlines and return formatted string
    return "\n".join(context_parts).strip()


def _count_documents(collection: Collection) -> int | None:
    """Return the collection's size, or None if the backend cannot report it."""
    try:
        return collection.count()
    except Exception:  # noqa: BLE001 - count is informational; never block discovery on it
        return None


def _humanize(value: str) -> str:
    """Turn a snake_case metadata value into a display label, e.g. 'apollo_11' -> 'Apollo 11'."""
    return value.replace("_", " ").title()


def _truncate(text: str, max_chars: int) -> str:
    """Shorten text to max_chars, marking where it was cut."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + " ... [truncated]"


def _openai_api_key() -> str:
    """Return the OpenAI key chat.py made available, preferring the one typed in the sidebar."""
    for env_var in API_KEY_ENV_VARS:
        if api_key := os.getenv(env_var):
            return api_key
    raise RuntimeError(
        f"No OpenAI API key for query embeddings: set one of {', '.join(API_KEY_ENV_VARS)}"
    )


def _stored_openai_model(collection: Collection) -> str:
    """Return the OpenAI embedding model the collection was built with, or raise if it wasn't."""
    embedding_function = (collection.configuration_json or {}).get(
        "embedding_function"
    ) or {}
    if embedding_function.get("name") != "openai":
        raise RuntimeError(
            f"Collection '{collection.name}' was not built with OpenAI embeddings "
            f"(stored config: {embedding_function}); rebuild it with embedding_pipeline.py"
        )
    return embedding_function["config"]["model_name"]
