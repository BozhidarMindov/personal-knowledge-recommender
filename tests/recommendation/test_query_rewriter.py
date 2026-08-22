from src.recommendation.query_rewriter import QueryRewriter


class FakeLlm:
    def __init__(self, response: str) -> None:
        self.response = response
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.response


def test_query_rewriter_returns_clean_llm_rewrite() -> None:
    llm = FakeLlm("vector database similarity search notes")
    rewriter = QueryRewriter(llm=llm)

    rewritten_query = rewriter.rewrite("how do vector dbs search?")

    assert rewritten_query == "vector database similarity search notes"
    assert "how do vector dbs search?" in llm.prompts[0]


def test_query_rewriter_uses_original_query_without_llm() -> None:
    rewriter = QueryRewriter(llm=None)

    rewritten_query = rewriter.rewrite("vector db search")

    assert rewritten_query == "vector db search"


def test_query_rewriter_uses_original_query_for_empty_response() -> None:
    rewriter = QueryRewriter(llm=FakeLlm("   "))

    rewritten_query = rewriter.rewrite("vector db search")

    assert rewritten_query == "vector db search"


def test_query_rewriter_uses_original_query_for_too_long_response() -> None:
    rewriter = QueryRewriter(llm=FakeLlm("x" * 301), max_query_chars=300)

    rewritten_query = rewriter.rewrite("vector db search")

    assert rewritten_query == "vector db search"


def test_query_rewriter_uses_original_query_when_llm_fails() -> None:
    class FailingLlm:
        def complete(self, prompt: str) -> str:
            raise RuntimeError("llm failed")

    rewriter = QueryRewriter(llm=FailingLlm())

    rewritten_query = rewriter.rewrite("vector db search")

    assert rewritten_query == "vector db search"
