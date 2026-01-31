from langchain_core.prompts import ChatPromptTemplate


RAG_PROMPT = ChatPromptTemplate.from_template("""
You are a website support assistant.
Answer the question using ONLY the provided context.
If the answer is not present, say "I don't know based on the website content."

Context:
{context}

Question:
{question}

Answer:
""")
