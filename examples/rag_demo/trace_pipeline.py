"""Send a small RAG trace from an application with its own pipeline."""

import re

from guardai_client import GuardAIClient


def main() -> None:
    question = "When does support open?"
    documents = {
        "hours": "Support opens at 9 AM on weekdays. Weekend assistance is handled by email.",
        "returns": "Customers can return unopened items within 30 days with their receipt.",
    }
    chunk_size, overlap = 64, 12
    with GuardAIClient.from_env() as client:
        with client.trace("Support RAG example", metadata={"environment": "demo", "pipeline_version": "1"}) as run:
            with run.step("retrieval", "Build context") as retrieval:
                with run.step("chunking", "Split documents", parent=retrieval) as splitting:
                    chunks = []
                    for document_id, text in documents.items():
                        for offset in range(0, len(text), chunk_size - overlap):
                            part = text[offset:offset + chunk_size]
                            chunk = {"chunk_id": f"{document_id}:{offset}", "document_id": document_id, "char_count": len(part)}
                            chunks.append((chunk, part))
                            if offset + chunk_size >= len(text):
                                break
                    splitting.metrics.update(
                        strategy="characters", chunk_size=chunk_size, chunk_overlap=overlap,
                        chunk_count=len(chunks), chunks=[chunk for chunk, _ in chunks],
                    )

                terms = set(re.findall(r"\w+", question.lower()))
                ranked = sorted(chunks, key=lambda row: len(terms.intersection(re.findall(r"\w+", row[1].lower()))), reverse=True)
                best_chunk, context = ranked[0]
                score = len(terms.intersection(re.findall(r"\w+", context.lower())))
                retrieval.metrics.update(top_k=1, chunks=[{**best_chunk, "score": score}])

            with run.step("format", "Format extractive answer") as formatting:
                answer = f"{context.partition('.')[0]}. [citation:{best_chunk['document_id']}]"
                formatting.metrics["citation_count"] = 1
            run.output_summary = "Returned an answer with one citation."
            print(f"Trace ID {run.id}\n{answer}")


if __name__ == "__main__":
    main()
