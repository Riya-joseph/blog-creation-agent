import json
import os

from dotenv import load_dotenv
from openai import OpenAI
from tavily import TavilyClient

load_dotenv()

MAX_ITERATIONS = 5
MIN_SCORE = 8
MAX_TOOL_CALLS = 5
MAX_SEARCH_RESULTS = 5

tools = [
    {
        "type": "function",
        "name": "search_web",
        "description": "Search the web for information about the query and return the answer.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"}
            },
            "required": ["query"]
        },
    }
]


def search_web(query: str) -> str:
    """
    Search the web for information about the query and return the answer using Tavily API.
    """
    api_key = os.environ.get("TAVILY_API_KEY")
    if not api_key:
        raise ValueError(
            "TAVILY_API_KEY environment variable is not set. "
            "Export your API key before running this script."
        )
    tavily_client = TavilyClient(api_key=api_key)
    try:
        response = tavily_client.search(query, max_results=MAX_SEARCH_RESULTS)
    except Exception as e:
        return json.dumps({"error": f"Error searching the web: {e}"})

    results = response.get("results", [])
    relevant = [
        r for r in results
        if isinstance(r, dict) and float(r.get("score", 0)) >= 0.3
    ]
    if not relevant:
        return json.dumps({"error": "No relevant results found for this query."})
    return json.dumps(relevant)

def get_openai_client() -> OpenAI:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY environment variable is not set. "
            "Export your API key before running this script."
        )
    return OpenAI(api_key=api_key)


def research(query: str, client: OpenAI | None = None) -> str:
    """
    Research the query using an llm model and return the answer.
    """

    SYSTEM_PROMPT = """
    You are a helpful assistant that researches the query and returns the answer.
    If the search results are not clearly relevant to the query, say so explicitly
    rather than guessing or substituting your own knowledge.

    Respond in JSON with the following keys:
    - results: a string with the search results
    - sufficient: a boolean indicating if the search results are sufficient to answer the query
    - reason: a string with the reason for the answer
    """

    USER_PROMPT = f"Research the following query: {query}"

    client = client or get_openai_client()

    response = client.responses.create(
        model="gpt-3.5-turbo",
        instructions=SYSTEM_PROMPT,
        input=USER_PROMPT,
        tools=tools,
        store=True,
    )

    tool_call_count = 0
    while True:
        function_calls = [
            item for item in response.output if item.type == "function_call"
        ]
        if not function_calls:
            break

        tool_call_count += 1
        if tool_call_count > MAX_TOOL_CALLS:
            raise ValueError(f"Max tool calls reached: {MAX_TOOL_CALLS}")

        tool_outputs = []
        for item in function_calls:
            if item.name == "search_web":
                arguments = json.loads(item.arguments)
                tool_result = search_web(arguments["query"])
            else:
                tool_result = json.dumps({"error": f"Unknown tool: {item.name}"})
            tool_outputs.append({
                "type": "function_call_output",
                "call_id": item.call_id,
                "output": tool_result,
            })

        response = client.responses.create(
            model="gpt-3.5-turbo",
            instructions=SYSTEM_PROMPT,
            previous_response_id=response.id,
            input=tool_outputs,
            tools=tools,
            store=True,
        )

    result = response.output_text.strip()
    try:
        parsed = json.loads(result)
        return {
            "results": parsed.get("results", ""),
            "sufficient": parsed.get("sufficient", False),
            "reason": parsed.get("reason", "No reason provided."),
        }
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Research returned invalid JSON: {result}") from exc


def writer(research_result: str, draft: str, feedback: str, client: OpenAI | None = None) -> str:
    """
    Write a blog post using the research_result for children between 4 and 8 years old using an llm model and return the post.
    The blog post should be in a simple and easy to understand language.
    The blog post should be in a fun and engaging way.
    The blog post should be based on the feedback provided.
    """
    SYSTEM_PROMPT = """
    You are a helpful assistant that writes a blog post for children between 4 and 8 years old.
    The blog post should be in a simple and easy to understand language.
    The blog post should be in a fun and engaging way that is easy to understand for children between 4 and 8 years old.
    Try to simplify difficult-but-legitimate topics. Use examples and analogies where appropriate.
    Avoid any age inappropriate content.
    """
    USER_PROMPT = f"Write a blog post about the following research result: {research_result}"

    client = client or get_openai_client()
    if draft:
        USER_PROMPT += f" with the following draft: {draft}"
    if feedback:
        USER_PROMPT += f" with the following feedback: {feedback}"

    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT},
        ],
    )
    return response.choices[0].message.content or ""


def critic(writer_result: str, previous_feedback: str = "", client: OpenAI | None = None) -> dict:
    """
    Critic the writer_result using an llm model and return score + structured feedback.
    If previous_feedback is given, the critic notes which prior issues are resolved
    vs. still outstanding, and flags anything new.
    """
    SYSTEM_PROMPT = """
    You are a helpful assistant that critiques a blog post written for children
    between 4 and 8 years old.
    Give a score out of 10 and feedback.
    The score should be based on the following criteria:
    - 1-5: The draft is not suitable for children between 4 and 8 years old.
    - 6-7: The draft is suitable for children between 4 and 8 years old, but could be improved.
    - 8-10: The draft is suitable for children between 4 and 8 years old and is well written.

    Critique on:
    - Is it in simple, easy to understand language for 4-8 year olds?
    - Is it fun and engaging for that age group?
    - Is the subject matter itself genuinely appropriate for 4-8 year olds —
  not just the tone, but the actual topic and any content being referenced
  or linked to?

    If you are given feedback from a previous round, check whether each prior
    issue has been resolved in this draft. For each issue, classify it as:
    - "resolved": no longer a problem in this draft
    - "recurring": still a problem, same as before
    - "new": a problem introduced in this draft that wasn't flagged before

    The score should reflect the issues if there are any. If there are any issues, the score should not go beyond the threshold 8.
    Respond in JSON with the following keys:
    - score: integer score out of 10 for this draft
    - issues: a list of objects, each with "issue" (string) and "status"
      (one of "resolved", "recurring", "new")
    - summary: a short overall feedback string for this round
    """

    USER_PROMPT = f"Critique the following draft:\n\n{writer_result}"
    if previous_feedback:
        USER_PROMPT += f"\n\nFeedback from the previous round:\n{previous_feedback}"

    client = client or get_openai_client()
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT},
        ],
        max_tokens=1000,
        temperature=0.2,
        response_format={"type": "json_object"},
    )

    content = response.choices[0].message.content or ""
    try:
        parsed = json.loads(content)
        return {
            "score": int(parsed["score"]),
            "issues": parsed.get("issues", []),
            "summary": parsed.get("summary", ""),
        }
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Critic returned invalid JSON: {content}") from exc


def feedback_for_writer(critic_result: dict) -> str:
    """
    Build a feedback string for the writer containing only unresolved issues
    (recurring + new) from the latest critic pass.
    """
    live_issues = [
        i["issue"] for i in critic_result["issues"]
        if i.get("status") in ("recurring", "new")
    ]
    if not live_issues:
        return critic_result.get("summary", "")
    return "\n".join(f"- {issue}" for issue in live_issues)


def main():
    state = {
        "stop_reason": None,
        "score": 0,
        "feedback": "",
        "iteration": 0,
        "writer_result": "",
        "history": [],
    }

    client = get_openai_client()
    query = input("Enter a query to research: ")
    print("Researching... this may take a while.")
    research_result = research(query, client=client)
    print("Researching... done")
    print(f"Research results: {research_result['results']}")
    if not research_result["sufficient"]:
        print("Research results are not sufficient to answer the query.")
        print(f"Reason: {research_result['reason']}")
        return

    print("Writing... this may take a while.")
    writer_result = writer(research_result, draft="", feedback="", client=client)
    print("Writing... done")

    print("Criticizing... this may take a while.")
    critic_result = critic(writer_result, client=client)  # no previous_feedback on round 0
    print("Criticizing... done")

    state["history"].append({
        "writer_result": writer_result,
        "score": critic_result["score"],
        "issues": critic_result["issues"],
        "iteration": state["iteration"],
    })

    while critic_result["score"] < MIN_SCORE and state["iteration"] < MAX_ITERATIONS:
        state["iteration"] += 1
        current_feedback = feedback_for_writer(critic_result)

        print("ReWriting... this may take a while.")
        writer_result = writer(
            research_result,
            draft=writer_result,
            feedback=current_feedback,
            client=client,
        )
        print("Writing... done")

        print("Criticizing... this may take a while.")
        # pass the previous round's feedback so the critic can judge resolution
        critic_result = critic(
            writer_result,
            previous_feedback=current_feedback,
            client=client,
        )
        print("Criticizing... done")

        state["history"].append({
            "writer_result": writer_result,
            "score": critic_result["score"],
            "issues": critic_result["issues"],
            "iteration": state["iteration"],
        })

    if critic_result["score"] >= MIN_SCORE:
        state["stop_reason"] = "Score is greater than or equal to the minimum score"
        state["score"] = critic_result["score"]
        state["feedback"] = critic_result.get("summary", "")
        state["writer_result"] = writer_result
    else:
        print("Max iterations reached. Fetching the best writer result.")
        best = max(state["history"], key=lambda r: (r["score"], r["iteration"]))
        state["stop_reason"] = "Max iterations reached"
        state["score"] = best["score"]
        state["feedback"] = best.get("issues", [])
        state["writer_result"] = best["writer_result"]

    print(f"Writer result: {state['writer_result']}")
    print(f"Stop reason: {state['stop_reason']}")
    print(f"Score: {state['score']} out of 10")
    print(f"Feedback: {state['feedback']}")
    print(f"Iterations: {len(state['history'])}")

if __name__ == "__main__":
    main()
