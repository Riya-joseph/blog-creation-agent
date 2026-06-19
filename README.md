# Blog Creation Agent

An AI agent pipeline that researches a topic on the web, writes a child-friendly blog post, and iteratively improves the draft using automated critique.

## How it works

The agent runs three stages in a loop:

1. **Research** — Uses OpenAI with a Tavily web search tool to gather information about your query. The model decides when search results are sufficient to proceed.
2. **Writer** — Drafts a blog post for children ages 4–8 using simple, fun language based on the research.
3. **Critic** — Scores the draft (1–10) and returns structured feedback on readability, engagement, and age-appropriateness.

If the critic score is below 8, the writer revises the draft using the feedback. This repeats up to 5 times. If the minimum score is never reached, the best-scoring draft from the run is returned.

```
Query → Research (web search) → Write → Critique → [Revise → Critique]* → Final post
```

## Requirements

- Python 3.10+
- [OpenAI API key](https://platform.openai.com/api-keys)
- [Tavily API key](https://tavily.com/)

## Setup

1. Clone the repository and enter the project directory:

   ```bash
   cd blog-creation-agent
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Create a `.env` file in the project root with your API keys:

   ```env
   OPENAI_API_KEY=your_openai_api_key
   TAVILY_API_KEY=your_tavily_api_key
   ```

## Usage

Run the agent interactively:

```bash
python main.py
```

You will be prompted to enter a research query. The agent prints progress as it researches, writes, and critiques, then outputs the final blog post along with the score, feedback, and number of iterations.

Example:

```
Enter a query to research: how do bees make honey
Researching... this may take a while.
Researching... done
Writing... this may take a while.
Writing... done
Criticizing... this may take a while.
Criticizing... done
Writer result: ...
Score: 8 out of 10
```

If research results are insufficient to answer the query, the pipeline stops before writing.

## Configuration

These constants at the top of `main.py` control agent behavior:

| Constant | Default | Description |
|----------|---------|-------------|
| `MAX_ITERATIONS` | 5 | Maximum writer/critic revision rounds |
| `MIN_SCORE` | 8 | Score (out of 10) required to accept a draft |
| `MAX_TOOL_CALLS` | 5 | Maximum web search tool calls per research run |
| `MAX_SEARCH_RESULTS` | 5 | Maximum Tavily results per search |

## Project structure

```
research-analysis-agent/
├── main.py           # Agent pipeline (research, writer, critic, main loop)
├── requirements.txt  # Python dependencies
└── .env              # API keys (not committed)
```

## Dependencies

- [openai](https://pypi.org/project/openai/) — LLM calls for research, writing, and critique
- [tavily-python](https://pypi.org/project/tavily/) — Web search
- [python-dotenv](https://pypi.org/project/python-dotenv/) — Load environment variables from `.env`
