---
---

# Superlinked

[Superlinked](https://superlinked.com) is a self-hosted inference engine (SIE) for embedding, reranking, and extraction. The `sie-chroma` package exposes SIE as a Chroma `EmbeddingFunction`, giving you access to 85+ dense and sparse embedding models (including multimodal models like CLIP and SigLIP) from a single endpoint.

## Installation

```bash
# Python
pip install sie-chroma
```

```bash
# TypeScript
pnpm add @superlinked/sie-chroma
```

You also need a running SIE instance. See the [Superlinked quickstart](https://superlinked.com/docs) for deployment options.

## Dense embeddings

```python
import chromadb
from sie_chroma import SIEEmbeddingFunction

embedding_function = SIEEmbeddingFunction(
    base_url="http://localhost:8080",
    model="BAAI/bge-m3",
)

client = chromadb.Client()
collection = client.create_collection(
    name="documents",
    embedding_function=embedding_function,
)

collection.add(
    documents=[
        "Machine learning is a subset of artificial intelligence.",
        "Neural networks are inspired by biological neurons.",
        "Deep learning uses multiple layers of neural networks.",
        "Python is popular for machine learning development.",
    ],
    ids=["doc1", "doc2", "doc3", "doc4"],
)

results = collection.query(
    query_texts=["What is deep learning?"],
    n_results=2,
)

for doc, distance in zip(results["documents"][0], results["distances"][0]):
    print(f"{distance:.4f}: {doc}")
```

Use `chromadb.PersistentClient("./chroma-data")` in place of `chromadb.Client()` for on-disk storage.

## Sparse embeddings (hybrid search on Chroma Cloud)

`SIESparseEmbeddingFunction` returns learned sparse vectors (SPLADE / BGE-M3) as `dict[int, float]` mappings, ready to use with Chroma Cloud's hybrid search:

```python
from sie_chroma import SIESparseEmbeddingFunction

sparse_ef = SIESparseEmbeddingFunction(
    base_url="http://localhost:8080",
    model="naver/splade-v3",
)
```

## Multimodal

SIE supports CLIP, SigLIP, and other multimodal models — embed images and text into the same space and query across modalities from a single Chroma collection.

## Links

- [Superlinked docs](https://superlinked.com/docs)
- [`sie-chroma` on PyPI](https://pypi.org/project/sie-chroma/)
- [`@superlinked/sie-chroma` on npm](https://www.npmjs.com/package/@superlinked/sie-chroma)
- [Superlinked on GitHub](https://github.com/superlinked/sie)
