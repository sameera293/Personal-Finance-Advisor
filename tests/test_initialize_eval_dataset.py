from types import SimpleNamespace

import pytest

import initialize_eval_dataset as initializer


@pytest.mark.parametrize(
    ("api_key", "dataset", "missing_name"),
    [
        (None, "finance-advisor-eval", "LANGSMITH_API_KEY"),
        ("test-key", None, "LANGSMITH_DATASET"),
    ],
)
def test_missing_configuration_is_reported_without_client_call(
    monkeypatch, api_key, dataset, missing_name
):
    monkeypatch.setattr(initializer, "load_dotenv", lambda **_: None)
    if api_key is None:
        monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    else:
        monkeypatch.setenv("LANGSMITH_API_KEY", api_key)
    if dataset is None:
        monkeypatch.delenv("LANGSMITH_DATASET", raising=False)
    else:
        monkeypatch.setenv("LANGSMITH_DATASET", dataset)
    monkeypatch.setattr(
        initializer, "Client", lambda **_: pytest.fail("LangSmith client must not be created")
    )

    with pytest.raises(RuntimeError, match=missing_name):
        initializer.main()


def test_loads_project_env_and_reuses_existing_dataset(monkeypatch, capsys):
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.delenv("LANGSMITH_DATASET", raising=False)
    dotenv_paths = []

    def fake_load_dotenv(*, dotenv_path):
        dotenv_paths.append(dotenv_path)
        monkeypatch.setenv("LANGSMITH_API_KEY", "test-key")
        monkeypatch.setenv("LANGSMITH_DATASET", "finance-advisor-eval")

    class FakeClient:
        def __init__(self, *, api_key):
            assert api_key == "test-key"

        def list_datasets(self, *, dataset_name):
            assert dataset_name == "finance-advisor-eval"
            return iter([SimpleNamespace(name=dataset_name, id="example-id")])

    monkeypatch.setattr(initializer, "load_dotenv", fake_load_dotenv)
    monkeypatch.setattr(initializer, "Client", FakeClient)

    initializer.main()

    assert dotenv_paths == [initializer.Path(initializer.__file__).with_name(".env")]
    output = capsys.readouterr().out
    assert "Dataset already exists: finance-advisor-eval" in output
    assert "test-key" not in output
