def test_langchain_llm_module_imports():
    from src.llm.langchain_llm import build_chat_model

    assert callable(build_chat_model)


def test_rag_modules_import():
    from src.rag.langchain_chat import answer_with_langchain
    from src.rag.llamaindex_retriever import build_or_get_index, retrieve_context

    assert callable(answer_with_langchain)
    assert callable(build_or_get_index)
    assert callable(retrieve_context)


def test_observability_exports():
    from src.observability import configure_langsmith, tracing_enabled

    assert callable(configure_langsmith)
    assert callable(tracing_enabled)
