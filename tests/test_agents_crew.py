from src.agents.crew import crewai_available, run_analysis_crew
from src.product.schemas import DocumentAnalysis
from src.utils.config import AppConfig


def test_crewai_available_is_bool():
    assert isinstance(crewai_available(), bool)


def test_run_analysis_crew_uses_langchain_when_crewai_missing(monkeypatch):
    cfg = AppConfig()
    expected = DocumentAnalysis(
        is_legal_document=True,
        document_type="NDA",
        title="NDA",
        overview="A short overview of the NDA between the parties.",
    )

    def fake_lc(config, *, title, context):
        assert title == "NDA.pdf"
        assert "excerpts" in context.lower() or len(context) > 0
        return expected, 1.23, config.llm.model_name, "langchain-agents"

    monkeypatch.setattr("src.agents.crew.crewai_available", lambda: False)
    monkeypatch.setattr("src.agents.crew._run_with_langchain_agents", fake_lc)

    analysis, latency, model, pipeline = run_analysis_crew(
        cfg, title="NDA.pdf", context="Non-disclosure excerpts here."
    )
    assert analysis is expected
    assert latency == 1.23
    assert pipeline == "langchain-agents"
    assert model == cfg.llm.model_name


def test_run_analysis_crew_prefers_crewai_when_available(monkeypatch):
    cfg = AppConfig()
    expected = DocumentAnalysis(
        is_legal_document=True,
        document_type="Offer",
        title="Offer",
        overview="Offer letter overview with salary and start date.",
    )

    def fake_crewai(config, *, title, context):
        return expected, 0.5, config.llm.model_name, "crewai"

    monkeypatch.setattr("src.agents.crew.crewai_available", lambda: True)
    monkeypatch.setattr("src.agents.crew._run_with_crewai", fake_crewai)

    analysis, latency, model, pipeline = run_analysis_crew(
        cfg, title="Offer.pdf", context="Offer letter excerpts."
    )
    assert analysis is expected
    assert pipeline == "crewai"
    assert latency == 0.5
    assert model
