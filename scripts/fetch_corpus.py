import json
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

QUERIES = [
    'abs:"agent memory"',
    'abs:"retrieval augmented generation"',
    'abs:"knowledge graph" AND abs:"language model"',
]
MAX_PER_QUERY = 25
OUT = Path("data/corpus.json")
ATOM = "{http://www.w3.org/2005/Atom}"


def fetch(query: str) -> list[dict]:
    params = {"search_query": query, "start": "0", "max_results": str(MAX_PER_QUERY), "sortBy": "relevance"}
    url = "http://export.arxiv.org/api/query?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(url, headers={"User-Agent": "graphrag-minimal/0.1 (local research)"})
    with urllib.request.urlopen(request, timeout=90) as response:
        root = ET.fromstring(response.read())
    documents = []
    for entry in root.findall(f"{ATOM}entry"):
        title = " ".join((entry.findtext(f"{ATOM}title") or "").split())
        summary = " ".join((entry.findtext(f"{ATOM}summary") or "").split())
        ident = (entry.findtext(f"{ATOM}id") or "").rsplit("/", 1)[-1]
        if title and summary:
            documents.append({"id": ident, "title": title, "text": summary})
    return documents


def main() -> None:
    seen: dict[str, dict] = {}
    for query in QUERIES:
        for document in fetch(query):
            seen.setdefault(document["id"], document)
    OUT.write_text(json.dumps(list(seen.values()), indent=1) + "\n")
    total = sum(len(d["text"]) for d in seen.values())
    print(f"wrote {OUT} with {len(seen)} abstracts, {total} chars")


if __name__ == "__main__":
    main()
