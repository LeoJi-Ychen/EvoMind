from __future__ import annotations

from typing import Any

from models.generative import BaseGenerativeModel, GenerationRequest


class LongTextProcessor:
    def __init__(self, model: BaseGenerativeModel, chunk_chars: int = 10_000, max_chunks: int = 64) -> None:
        self.model = model
        self.chunk_chars = chunk_chars
        self.max_chunks = max_chunks

    def summarize(self, text: str, instruction: str = "总结全文") -> dict[str, Any]:
        chunks = self._chunks(text)
        if len(chunks) > self.max_chunks:
            raise ValueError(f"长文本分块超过上限 {self.max_chunks}")
        summaries = []
        for index, chunk in enumerate(chunks, 1):
            response = self.model.generate(GenerationRequest(
                prompt=f"请{instruction}。这是第 {index}/{len(chunks)} 段，保留关键事实和本段引用标记 [片段{index}]。\n{chunk}",
                system_prompt="你是奇点的长文分段分析器，只依据文本，不补造资料。",
                max_tokens=500, temperature=0.1, seed=42 + index,
                metadata={"purpose": "long_text_map", "chunk": index},
            ))
            summaries.append(f"[片段{index}] {response.text.strip()}")
        if len(chunks) == 1:
            final = summaries[0]
        else:
            response = self.model.generate(GenerationRequest(
                prompt="请综合以下分段摘要，去除重复，保留重要结论、事实与引用标记：\n" + "\n".join(summaries),
                system_prompt="你是奇点的长文综合器，不得加入分段摘要中没有的事实。",
                max_tokens=800, temperature=0.1, seed=42,
                metadata={"purpose": "long_text_reduce"},
            ))
            final = response.text.strip()
        return {
            "summary": final, "chunks": len(chunks), "characters": len(text),
            "chunk_summaries": summaries, "method": "map_reduce_with_chunk_citations",
        }

    def _chunks(self, text: str) -> list[str]:
        text = text.strip()
        if not text:
            raise ValueError("长文本不能为空")
        chunks = []
        current = ""
        for paragraph in text.split("\n\n"):
            if len(current) + len(paragraph) + 2 > self.chunk_chars and current:
                chunks.append(current)
                current = ""
            while len(paragraph) > self.chunk_chars:
                if current:
                    chunks.append(current)
                    current = ""
                chunks.append(paragraph[: self.chunk_chars])
                paragraph = paragraph[self.chunk_chars :]
            current += ("\n\n" if current else "") + paragraph
        if current:
            chunks.append(current)
        return chunks
