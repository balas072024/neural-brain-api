"""Shared fixtures. Environment is set before the app is imported."""
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

os.environ["AUTO_PULL_MODELS"] = "false"
os.environ["NEURAL_BRAIN_DATA_DIR"] = tempfile.mkdtemp(prefix="neural-brain-test-")
for _var in ("NEURAL_BRAIN_API_KEYS", "NEURAL_BRAIN_ADMIN_KEY", "NEURAL_BRAIN_CORS_ORIGINS",
             "NEURAL_BRAIN_CACHE_SAMPLED", "NEURAL_BRAIN_JUDGE_MODEL",
             "NEURAL_BRAIN_JUDGE_SAMPLE_RATE"):
    os.environ.pop(_var, None)

import pytest  # noqa: E402

from core.brain import (  # noqa: E402
    CompletionResponse, ModelConfig, NeuralBrain, ProviderConfig, ProviderType,
)


@pytest.fixture(autouse=True)
def _clean_auth_env(monkeypatch):
    monkeypatch.delenv("NEURAL_BRAIN_API_KEYS", raising=False)
    monkeypatch.delenv("NEURAL_BRAIN_ADMIN_KEY", raising=False)


class FakeProvider:
    """Stands in for the network. Scripts an answer (or an error) per model id."""

    def __init__(self):
        self.answers = {}
        self.calls = []

    def set(self, model_id, content="A perfectly reasonable answer.", error=None,
            latency_ms=500.0, finish_reason="stop"):
        self.answers[model_id] = (content, error, latency_ms, finish_reason)

    async def __call__(self, model, req):
        self.calls.append(model.id)
        content, error, latency_ms, finish_reason = self.answers.get(
            model.id, ("A perfectly reasonable answer.", None, 500.0, "stop"))
        if error:
            raise RuntimeError(error)
        return CompletionResponse(
            id="x", content=content, model=model.id, provider=model.provider.value,
            usage={"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
            cost=0.01, latency_ms=latency_ms, finish_reason=finish_reason,
            request_id=f"req-{len(self.calls)}",
        )


@pytest.fixture
def brain(tmp_path, monkeypatch):
    """A NeuralBrain with two fake local models and no network."""
    monkeypatch.setenv("NEURAL_BRAIN_DATA_DIR", str(tmp_path))
    b = NeuralBrain()
    b.models.clear()
    for mid in ("test/alpha", "test/beta"):
        b.models[mid] = ModelConfig(id=mid, provider=ProviderType.CUSTOM, name=mid, is_local=True)
    b.providers = {ProviderType.CUSTOM: ProviderConfig(
        type=ProviderType.CUSTOM, name="fake", base_url="http://fake", rate_limit_rpm=1000)}
    b.router.models = b.models
    fake = FakeProvider()
    b._call_provider = fake
    b.fake = fake
    return b
