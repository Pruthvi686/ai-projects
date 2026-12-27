# AI engineering projects

Three small, tested projects covering how LLM systems are built, controlled and checked. Pruthvi Teja Surpani · [LinkedIn](https://www.linkedin.com/in/pruthvi-teja) · [Machine learning projects](https://github.com/Pruthvi686/ml-projects)

| Project | What it shows | Measured in this repo |
|---|---|---|
| [Document Q&A (RAG)](document-qa-rag) | Hybrid search, citations, refusing when there is no answer | Right section in the top 3 for 90% of test questions, up from 75% with keywords only |
| [Support agent (MCP + LangGraph)](support-agent-mcp) | Tool use, human approval, limits a prompt can't bypass | 9 tests, including one where the model is tricked |
| [LLM evaluation](llm-evaluation) | Test cases, comparing versions, blocking bad releases | Blocked two changes that broke safety cases |

**What the numbers cover.** They were measured **without an LLM**, so anyone can reproduce them with no API key. The documents, customers and test questions are made up. All three projects can call any OpenAI-compatible API, including a free local model through Ollama. That code is tested against a stand-in server, not a live model.

## Run it

```bash
cd document-qa-rag           # or any other project
pip install -r requirements.txt
```

To use a model:

```bash
export LLM_BASE_URL=http://localhost:11434/v1   # Ollama; or your provider's address
export LLM_MODEL=<model name>
export LLM_API_KEY=<key, if the provider needs one>
```

Run a project's tests with `pip install pytest`, then `pytest` inside its folder.
