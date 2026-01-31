from dotenv import load_dotenv
load_dotenv()

from crawler.crawl import crawl_website
from processing.chunk import split_documents
from vectorstore.store import create_vectorstore
from rag.chain import build_rag_chain


def main():
    website_url = "https://arnabbaruah009.github.io/arnabBaruah009/"

    print("Crawling website...")
    documents = crawl_website(website_url)

    print(f"Crawled {len(documents)} pages")

    print("Splitting documents...")
    chunks = split_documents(documents)

    print(f"Created {len(chunks)} chunks")

    print("Creating vector store...")
    vectorstore = create_vectorstore(chunks)

    print("Building RAG chain...")
    rag_chain = build_rag_chain(vectorstore)

    print("\nRAG Bot ready! Ask questions (type 'exit' to quit)\n")

    while True:
        question = input("Question: ")
        if question.lower() == "exit":
            break

        answer = rag_chain.invoke(question)
        print(f"\nAnswer: {answer}\n")


if __name__ == "__main__":
    main()
