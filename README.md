# NASA RAG Chat Project - Student Learning Version

A hands-on learning project for building a Retrieval-Augmented Generation (RAG) system with real-time evaluation capabilities. This project teaches students to create a complete RAG pipeline from document processing to interactive chat interface.

## 🎯 Learning Objectives

By completing this project, students will learn to:
- Build document embedding pipelines with ChromaDB and OpenAI
- Implement RAG retrieval systems with semantic search
- Create LLM client integrations with conversation management
- Develop real-time evaluation systems using RAGAS metrics
- Build interactive chat interfaces with Streamlit
- Handle error scenarios and edge cases in production systems

## 📁 Project Structure

```
/
├── chat.py                 # Main Streamlit chat application (TODO-based)
├── embedding_pipeline.py   # ChromaDB embedding pipeline (TODO-based)
├── llm_client.py           # OpenAI LLM client wrapper (TODO-based)
├── rag_client.py           # RAG system client (TODO-based)
├── ragas_evaluator.py      # RAGAS evaluation metrics (TODO-based)
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- OpenAI API key
- Basic understanding of Python, APIs, and vector databases
- Familiarity with machine learning concepts

### Installation

1. **Open the project folder.** The Udacity workspace opens here automatically.
   *(If you cloned the GitHub repo instead, `cd Project-NASA-Mission-Intelligence-Starter` first.)*


2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up your OpenAI API key**:
   ```bash
   export OPENAI_API_KEY="your-api-key-here"
   ```

### RAGAS 0.4.3 — VertexAI Import Compatibility Fix

#### Issue

```bash
python -W ignore -c "import ragas; print('RAGAS:', ragas.__version__)"
```

RAGAS `0.4.3` imports `ChatVertexAI` and `VertexAI` from the older `langchain-community` package paths.

With newer LangChain versions, these integrations are provided by `langchain-google-vertexai`, causing:

```text
ImportError: cannot import name 'ChatVertexAI'
```

#### Fix

Update the imports in RAGAS's `llms/base.py`. In the terminal you will use for the next steps, store its path (on the Udacity workspace it is under `/opt/venv/lib/python3.x/site-packages/ragas/`, and the Python version differs between workspaces):

```bash
RAGAS_BASE=$(python -c "import importlib.util, os; print(os.path.join(os.path.dirname(importlib.util.find_spec('ragas').origin), 'llms', 'base.py'))")
echo "$RAGAS_BASE"
```

Replace:

```python
from langchain_community.chat_models.vertexai import ChatVertexAI
from langchain_community.llms import VertexAI
```

with:

```python
from langchain_google_vertexai import ChatVertexAI
from langchain_google_vertexai import VertexAI
```

Using `sed`:

```bash
sed -i 's/from langchain_community.chat_models.vertexai import ChatVertexAI/from langchain_google_vertexai import ChatVertexAI/' "$RAGAS_BASE"

sed -i 's/from langchain_community.llms import VertexAI/from langchain_google_vertexai import VertexAI/' "$RAGAS_BASE"
```

#### Verification

Verify that the imports were updated:

```bash
grep -n "VertexAI" "$RAGAS_BASE"
```

Expected:

```text
12:from langchain_google_vertexai import ChatVertexAI
13:from langchain_google_vertexai import VertexAI
43:    ChatVertexAI,
44:    VertexAI,
```

Verify the VertexAI integration:

```bash
python -c "from langchain_google_vertexai import ChatVertexAI; print('Vertex import OK')"
```

Finally, verify RAGAS:

```bash
python -W ignore -c "import ragas; print('RAGAS:', ragas.__version__)"
```

Expected:

```text
RAGAS: 0.4.3
```

> **Note:** This modifies the installed RAGAS package under `/opt/venv`. The change may need to be reapplied if the virtual environment or RAGAS package is reinstalled or upgraded.

![RAGAS package fix](fix_ragas.png)

## 📚 Learning Path

This project follows a structured learning approach where each file contains TODO comments guiding you through the implementation. Complete the files in this recommended order:

### **Phase 1: Core Infrastructure**

#### 1. **LLM Client (`llm_client.py`)** - *Estimated Time: 2-3 hours*
**What you'll learn:**
- OpenAI Chat Completions API integration
- System prompt engineering for domain expertise
- Conversation history management
- Context integration strategies
- Model parameter tuning (temperature, max_tokens)

**Key TODOs:**
- Define system prompt for NASA expertise
- Set context in messages
- Add chat history management
- Create OpenAI Client
- Send request to OpenAI and return response

#### 2. **RAG Client (`rag_client.py`)** - *Estimated Time: 3-4 hours*
**What you'll learn:**
- ChromaDB backend discovery and connection
- Semantic search with metadata filtering
- Document retrieval optimization
- Context formatting for LLM consumption

**Key TODOs:**
- Discover available ChromaDB collections
- Initialize RAG system with database connections
- Implement document retrieval with optional filtering
- Format retrieved documents into structured context

#### 3. **Embedding Pipeline (`embedding_pipeline.py`)** - *Estimated Time: 6-8 hours*
**What you'll learn:**
- Document processing and text chunking strategies
- OpenAI embeddings generation
- ChromaDB collection management
- Metadata extraction and organization
- Batch processing and error handling
- Command-line interface development

**Key TODOs:**
- Initialize OpenAI client and ChromaDB
- Implement intelligent text chunking with overlap
- Create document management methods
- Build metadata extraction from file paths
- Implement batch document processing
- Create command-line interface

### **Phase 2: Evaluation and Interface**

#### 4. **RAGAS Evaluator (`ragas_evaluator.py`)** - *Estimated Time: 2-3 hours*
**What you'll learn:**
- Response quality evaluation metrics
- RAGAS framework integration
- Multi-dimensional assessment (relevancy, faithfulness, precision)
- Evaluation data structure management

**Key TODOs:**
- Create evaluator LLM and embeddings
- Define evaluation metrics instances
- Evaluate responses using multiple metrics
- Return comprehensive evaluation results

#### 5. **Chat Application (`chat.py`)** - *Estimated Time: 4-5 hours*
**What you'll learn:**
- Streamlit web application development
- Real-time evaluation integration
- User interface design for RAG systems
- Session state management
- Configuration and settings management

**Key TODOs:**
- Integrate all components (RAG, LLM, evaluation)
- Build interactive chat interface
- Implement real-time quality metrics display
- Handle user configuration and backend selection

## 🛠️ Implementation Guidelines

### **TODO-Based Learning Approach**
Each file contains strategically placed TODO comments that guide you through:
1. **Understanding the purpose** of each function/method
2. **Implementing core logic** step by step
3. **Handling edge cases** and error scenarios
4. **Integrating components** effectively

### **Code Quality Standards**
- Follow Python PEP 8 style guidelines
- Add comprehensive error handling
- Include informative logging statements
- Write clear docstrings for all functions
- Use type hints for better code clarity

### **Testing Strategy**
- Test each component individually before integration
- Use small datasets for initial testing
- Verify API connections before processing large batches
- Test edge cases (empty files, network errors, invalid inputs)

## 📊 Data Requirements

### **Expected Data Structure**
The system expects NASA document data organized in folders:
```
data_text/
├── apollo11/           # Apollo 11 mission documents
│   ├── *.txt          # Text files with mission data
├── apollo13/           # Apollo 13 mission documents
│   ├── *.txt          # Text files with mission data
└── challenger/         # Challenger mission documents
    ├── *.txt          # Text files with mission data
```

### **Supported Document Types**
- Plain text files (.txt)
- Mission transcripts
- Technical documents
- Audio transcriptions
- Flight plans and procedures

## 🧪 Testing Your Implementation

### **Component Testing**

1. **Test LLM Client**:
   ```python
   from llm_client import generate_response
   response = generate_response(api_key, "What was Apollo 11?", "", [])
   print(response)
   ```

2. **Test RAG Client**:
   ```python
   from rag_client import discover_chroma_backends
   backends = discover_chroma_backends()
   print(backends)
   ```

3. **Test Embedding Pipeline**:
   ```bash
   python embedding_pipeline.py --openai-key YOUR_KEY --stats-only
   ```

4. **Test Evaluation**:
   ```python
   from ragas_evaluator import evaluate_response_quality
   scores = evaluate_response_quality("question", "answer", ["context"])
   print(scores)
   ```

### **Integration Testing**

1. **Run the complete pipeline**:
   ```bash
   # Process documents
   python embedding_pipeline.py --openai-key YOUR_KEY --data-path ./data_text
   
   # Launch chat interface
   streamlit run chat.py
   ```

## 🎓 Learning Checkpoints

### **Checkpoint 1: Basic Functionality**
- [ ] LLM client generates responses
- [ ] RAG client discovers ChromaDB backends
- [ ] Embedding pipeline processes sample files
- [ ] Evaluation system calculates basic metrics

### **Checkpoint 2: Integration**
- [ ] Components work together seamlessly
- [ ] Chat interface loads and responds to queries
- [ ] Real-time evaluation displays metrics
- [ ] Error handling works correctly

### **Checkpoint 3: Advanced Features**
- [ ] Mission-specific filtering works
- [ ] Conversation history is maintained
- [ ] Batch processing handles large datasets
- [ ] Performance is acceptable for interactive use

## 🚨 Common Challenges and Solutions

### **API Integration Issues**
- **Problem**: OpenAI API key errors
- **Solution**: Verify key is set correctly and has sufficient credits

### **ChromaDB Connection Issues**
- **Problem**: Collection not found errors
- **Solution**: Run embedding pipeline first to create collections

### **Memory and Performance Issues**
- **Problem**: Out of memory during processing
- **Solution**: Reduce batch sizes and chunk sizes

### **Evaluation Errors**
- **Problem**: RAGAS evaluation fails
- **Solution**: Ensure all dependencies are installed and contexts are properly formatted
- **Problem**: Retrieval fails with "Could not build embedding function openai from config"
- **Solution**: Update `rag_client.py`; it now attaches the OpenAI query embedding function itself using the key from the sidebar, so it no longer depends on which env var name was saved when the collection was built

## 📈 Success Metrics

Your implementation is successful when:
1. **Functionality**: All components work individually and together
2. **User Experience**: Chat interface is responsive and intuitive
3. **Quality**: Responses are relevant and well-sourced
4. **Evaluation**: Metrics provide meaningful quality assessment
5. **Robustness**: System handles errors gracefully
6. **Performance**: Response times are acceptable for interactive use

## 🔧 Configuration Options

### **Embedding Pipeline**
Set via `embedding_pipeline.py` command-line flags:
- Chunk size and overlap settings - `--chunk-size` (default `500`) and `--chunk-overlap` (default `100`); overlap must be smaller than the chunk size. Chunks break after the last sentence ending, else the last line break, in the second half of each window, and carry `chunk_index` / `total_chunks` metadata
- Batch processing parameters - `--batch-size` (default `50`): chunks embedded in one OpenAI request and written per ChromaDB batch, so a full run is a few hundred API calls rather than one per chunk
- Update modes for existing documents - `--update-mode`: `skip` (default; existing chunks are not re-embedded, so re-runs make no API calls), `update` (re-embed existing chunks), or `replace` (delete a file's chunks, then re-add, which also removes chunks left over when a file shrinks)
- Embedding model selection - `--embedding-model` (default `text-embedding-3-small`)
- Data location - `--data-path` must point at the folder containing `apollo11/`, `apollo13/`, and `challenger/`; for this project that is `./data_text` (the default `.` finds no files and logs a warning)

Document IDs are stable (`<mission>_<source>_chunk_0001`), so re-runs and updates target the same chunks. A file that fails, including a failed embedding request, is logged and counted under `Errors` while the rest continue. The key from `--openai-key` is exported as `CHROMA_OPENAI_API_KEY` for the run so ChromaDB persists the OpenAI embedding function (by env var name, never the key) with the collection; the pipeline stops with an error if a collection's stored embedding function is not OpenAI, since `rag_client.py` could not query it compatibly.

### **LLM Client**
Set as constants at the top of `llm_client.py`:
- Model selection (gpt-4.1-mini, gpt-4.1, gpt-4o) - chosen in the chat sidebar
- Temperature and creativity settings - `TEMPERATURE` (default `0`, for reproducible grounded answers)
- Maximum token limits - `MAX_COMPLETION_TOKENS` (default `500`)
- Conversation history length - `MAX_HISTORY_MESSAGES` (default `10`; only the most recent turns are sent)

The system prompt, retrieved context, and chat history are sent as separate messages. Context is wrapped in a `<context>` block that the model treats as reference data only; when it holds no answer, the model replies "I don't know based on the available mission documents."

### **RAG System**
Set as constants at the top of `rag_client.py`:
- Number of documents to retrieve - "Documents to retrieve" slider in the chat sidebar (1-10, default 3)
- Mission-specific filtering options - `retrieve_documents(..., mission_filter=...)` matches the `mission` metadata; `None`, `""`, `"all"`, or `"all missions"` disables filtering, and display names such as `"Apollo 11"` map to stored values such as `apollo_11`
- Backend discovery - any directory whose name starts with `CHROMA_DIR_PREFIX` (`"chroma"`) in the directory the app is launched from, so run `streamlit run chat.py` from the project root
- Context length - each retrieved chunk is capped at `MAX_DOCUMENT_CHARS` (default `2000`) and labelled `[Source N] Mission | Source | Category` so answers can cite it
- Similarity thresholds - not applied; the top `n_results` matches are always returned

The collection is opened with the embedding function it was created with (rebuilt by ChromaDB from the collection's persisted config), so queries need `CHROMA_OPENAI_API_KEY` set; `chat.py` sets it from the API key you enter.

### **Evaluation System**
Set in `ragas_evaluator.py` and the chat sidebar:
- Metric selection and weighting - reference-free RAGAS metrics, unweighted, since the chat has no ground-truth answer: `answer_relevancy` (always), plus `faithfulness` and `llm_context_precision_without_reference` when documents were retrieved. The evaluator uses `EVALUATOR_LLM_MODEL` (`gpt-4.1-mini`, temperature 0) and `EVALUATOR_EMBEDDING_MODEL` (`text-embedding-3-small`)
- Evaluation frequency settings - every response is evaluated while "Enable RAGAS Evaluation" is checked in the sidebar; each evaluation makes several OpenAI calls and adds roughly 5-15 seconds per answer
- Display preferences - scores appear in the sidebar from 0 to 1. Metrics that produce no score (NaN) are omitted rather than shown, and API failures appear as "Evaluation failed: ..."

The evaluator reads the API key from `CHROMA_OPENAI_API_KEY` (set by `chat.py` from the sidebar) or `OPENAI_API_KEY`. A correct "I don't know" answer scores 0.0 on all three metrics, which is how RAGAS scores refusals rather than an error. `faithfulness` only counts claims supported by the chunks retrieved for that question, so a correct fact found elsewhere in the corpus can still lower it.

Sample questions, expected and actual responses, and RAGAS scores from manual testing are recorded in `evaluation_dataset.txt`.

## 🏆 Extension Opportunities

Once you complete the basic implementation, consider these enhancements:

1. **Advanced Retrieval**: Implement hybrid search (semantic + keyword)
2. **Multi-modal Support**: Add support for images and audio
3. **Performance Optimization**: Add caching and parallel processing
4. **Advanced Evaluation**: Implement custom metrics for domain-specific quality
5. **Deployment**: Containerize and deploy to cloud platforms
6. **Monitoring**: Add comprehensive logging and monitoring
7. **Security**: Implement authentication and rate limiting

## 📚 Learning Resources

- [ChromaDB Documentation](https://docs.trychroma.com/)
- [OpenAI API Documentation](https://platform.openai.com/docs)
- [RAGAS Documentation](https://docs.ragas.io/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [RAG System Design Patterns](https://python.langchain.com/docs/use_cases/question_answering/)

## 🤝 Getting Help

If you encounter issues:
1. Check the TODO comments for guidance
2. Review error messages carefully
3. Test components individually
4. Verify API keys and dependencies
5. Check data format and structure

## 📝 Submission Guidelines

When submitting your completed project:
1. Ensure all TODO items are implemented
2. Test the complete workflow end-to-end
3. Include a brief report on challenges faced and solutions found
4. Document any additional features or improvements you added
5. Provide sample queries and expected responses

---

**Good luck with your RAG system implementation!** This project will give you hands-on experience with modern AI application development, from data processing to user interface design. Take your time with each component and don't hesitate to experiment with different approaches and parameters.
