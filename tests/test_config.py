import json

import config


def test_modality_for():
    assert config.modality_for(".PDF") == "pdf"
    assert config.modality_for(".mp3") == "audio"
    assert config.modality_for(".mp4") == "video"
    assert config.modality_for(".png") == "image"
    assert config.modality_for(".txt") == "text"
    assert config.modality_for(".xyz") is None


def test_get_helpers(monkeypatch):
    monkeypatch.setenv("X_INT", "7")
    monkeypatch.setenv("X_FLOAT", "1.5")
    monkeypatch.setenv("X_BOOL", "yes")
    monkeypatch.setenv("X_BAD_INT", "nope")
    assert config._get_int("X_INT", 0) == 7
    assert config._get_float("X_FLOAT", 0.0) == 1.5
    assert config._get_bool("X_BOOL", False) is True
    assert config._get_int("X_BAD_INT", 3) == 3  # fallback on ValueError
    assert config._get_bool("X_MISSING", True) is True


def test_check_reports(monkeypatch, capsys):
    # ffmpeg/tesseract present; ollama reachable with both models; tavily ok.
    monkeypatch.setattr(config.shutil, "which", lambda name: f"/usr/bin/{name}")
    payload = json.dumps({"models": [{"name": "qwen2.5:3b"}, {"name": "nomic-embed-text"}]})

    class FakeResp:
        def read(self): return payload.encode()
        def __enter__(self): return self
        def __exit__(self, *a): return False

    monkeypatch.setattr(config, "TAVILY_API_KEY", "tvly-abc")
    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: FakeResp())
    assert config.check() is True
    assert "All hard requirements met" in capsys.readouterr().out


def test_check_ollama_unreachable(monkeypatch):
    monkeypatch.setattr(config.shutil, "which", lambda name: None)
    import urllib.error
    import urllib.request

    def boom(*a, **k):
        raise urllib.error.URLError("down")
    monkeypatch.setattr(urllib.request, "urlopen", boom)
    assert config.check(verbose=False) is False
