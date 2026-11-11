from src.utils.config import AgenticConfig, AppConfig, load_config


def test_agentic_defaults_enabled():
    cfg = AppConfig()
    assert cfg.agentic.enabled is True
    assert cfg.agentic.use_crew_for_analysis is True
    assert cfg.agentic.use_llamaindex_langchain_chat is True


def test_yaml_loads_agentic_block():
    cfg = load_config("configs/config.yaml", force_reload=True)
    assert isinstance(cfg.agentic, AgenticConfig)
    assert cfg.observability.langsmith_project == "clauseplain"
