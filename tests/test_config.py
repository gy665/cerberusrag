from app.config import Settings


def test_default_settings_load():
    cfg = Settings(_env_file=None)
    assert cfg.qdrant_collection == "techcorp_docs"
    assert "CANARY" in cfg.canary_secret