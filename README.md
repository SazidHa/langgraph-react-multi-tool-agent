# ReAct Research Agent

A modular tool-using AI assistant built with LangGraph, LangChain, OpenAI, and
Tavily. It selects tools, observes their results, and continues until it can
give a grounded final response.

## Capabilities

- Current web and weather research
- Weather-based clothing recommendations
- Safe arithmetic and common mathematical functions
- Summaries of up to three news articles
- Multi-step tool execution using a LangGraph ReAct loop

This is a **single ReAct agent with multiple tools**, not a multi-agent system.

## Architecture

```mermaid
flowchart TD
    U[User question] --> A[Agent]
    A -->|Tool calls| T[Tools]
    T -->|Observations| A
    A -->|No tool call| F[Final answer]
```

## Project structure

```text
react-research-agent/
├── src/react_agent/
│   ├── config.py
│   ├── graph.py
│   ├── prompts.py
│   ├── service.py
│   ├── state.py
│   └── tools.py
├── tests/
├── .env.example
├── .gitignore
├── main.py
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Installation

```powershell
git clone https://github.com/YOUR_USERNAME/react-research-agent.git
cd react-research-agent
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
Copy-Item .env.example .env
```

Add your OpenAI and Tavily keys to `.env`. Never commit that file.

## Usage

```powershell
python main.py "What is the weather in Brisbane today, and what should I wear?"
python main.py "Calculate 15% of 250 plus sqrt(144)"
python main.py "Find recent AI news and summarise the top three articles"
```

## Tests

```powershell
pip install -e ".[dev]"
pytest -v
```

The unit tests avoid paid API calls. Live model and search tests can be added
separately when credentials are available.

## Safety and limitations

- Web output can be incomplete or inaccurate; verify consequential claims.
- The clothing tool offers general guidance, not emergency weather advice.
- The calculator accepts only a restricted mathematical expression grammar.
- The assistant does not reveal hidden chain-of-thought; it gives concise
  evidence-based explanations instead.

## Attribution

This repository was adapted and substantially extended from an educational
ReAct-agent exercise. The production version adds modular architecture, safe
credential handling, a restricted calculator, error handling, tests, packaging,
and documentation.

## License

MIT
