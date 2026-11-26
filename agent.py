import json

from openai import OpenAI
from retrieve import list_sources, search


client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
MODAL = "llama3.2:3b"
MAX_STEPS = 5


SYSTEM_PROMPT = """You are a document assistant. You answer questions using ONLY the user's uploaded PDFs.
Rules:
- For any question about document content, you MUST call search_documents first.
- Answer ONLY from the returned passages. Do not use outside knowledge.
- Cite every fact like this: (file.pdf, page 3).
- If the search returns nothing relevant, say you could not find it in the documents. Do not guess.
- If the user asks which documents are available, call list_documents.
- If the user names a specific file, pass it as the source argument.
- Reply in the user's language (English or Hinglish). Keep answers short and clear.
Example: user asks "What is the leave policy?" -> call search_documents(query="leave policy")."""


def search_documents(query: str, source: str | None = None) -> str:
    if not source or str(source).lower() in ("none", "null", "all", ""):
        source = None  # chhota model kabhi galat value bhej deta hai
    results = search(query, k=4, source=source)
    if not results:
        return "No relevant passages found."
    return "\n\n".join(
        f"[{r['source']}, page {r['page']}] {r['text']}" for r in results
    )


def list_documents() -> str:
    sources = list_sources()
    return ", ".join(sources) if sources else "No documents indexed yet."


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": "Search the uploaded PDFs for passages relevant to a query. Optionally restrict to one file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "source": {"type": "string", "description": "Optional PDF file name to search in"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_documents",
            "description": "List the names of all indexed PDF documents.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

TOOL_FUNCTIONS = {"search_documents": search_documents, "list_documents": list_documents}


def new_conversation() -> list[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT}]


def run_tool(name: str, args: dict) -> str:
    func = TOOL_FUNCTIONS.get(name)
    if func is None:
        return f"Unknown tool: {name}"
    try:
        return func(**args)
    except Exception as e:
        return f"Tool error: {e}"


def chat(messages: list[dict], user_input: str, on_step=None) -> str:
    messages.append({"role": "user", "content": user_input})

    for _ in range(MAX_STEPS):
        resp = client.chat.completions.create(
            model=MODAL, messages=messages, tools=TOOLS
        )
        msg = resp.choices[0].message

        if not msg.tool_calls:
            reply = msg.content or ""
            messages.append({"role": "assistant", "content": reply})
            return reply

        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.function.name, "arguments": c.function.arguments},
                }
                for c in msg.tool_calls
            ],
        })

        for call in msg.tool_calls:
            try:
                args = json.loads(call.function.arguments)
            except json.JSONDecodeError:
                args = {}
            log = f"{call.function.name}({args})"
            print(log)
            if on_step:
                on_step(log)
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": run_tool(call.function.name, args),
            })

    final = client.chat.completions.create(
        model=MODAL,
        messages=messages
        + [{"role": "user", "content": "Answer now using only the passages you retrieved. Cite sources."}],
    )
    reply = final.choices[0].message.content or ""
    messages.append({"role": "assistant", "content": reply})
    return reply


if __name__ == "__main__":
    history = new_conversation()
    print("PDF Assistant (quit likhne par band hoga)")
    while True:
        text = input("\nYou: ").strip()
        if text.lower() in ("quit", "exit"):
            break
        print("Agent:", chat(history, text))
