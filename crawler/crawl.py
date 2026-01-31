import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from langchain_core.documents import Document


def crawl_website(start_url: str, max_pages: int = 5):
    visited = set()
    to_visit = [start_url]
    documents = []

    while to_visit and len(visited) < max_pages:
        url = to_visit.pop(0)
        if url in visited:
            continue

        try:
            response = requests.get(url, timeout=10)
            soup = BeautifulSoup(response.text, "html.parser")

            # Remove noisy elements
            for tag in soup(["script", "style", "nav", "footer", "header"]):
                tag.decompose()

            text = soup.get_text(separator=" ", strip=True)

            if text:
                documents.append(
                    Document(
                        page_content=text,
                        metadata={"source": url}
                    )
                )

            visited.add(url)

            # Discover internal links
            for link in soup.find_all("a", href=True):
                full_url = urljoin(start_url, link["href"])
                if urlparse(full_url).netloc == urlparse(start_url).netloc:
                    to_visit.append(full_url)

        except Exception as e:
            print(f"[WARN] Failed to crawl {url}: {e}")

    return documents
