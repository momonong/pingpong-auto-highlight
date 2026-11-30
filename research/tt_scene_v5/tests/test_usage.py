from research.tt_full_corpus import reviews
from research.tt_scene_v5.review import ASTRA, SOL


def test_report_groups_cost_by_ledger_models_with_offline_defaults(monkeypatch):
    monkeypatch.setattr(reviews, "STAGES", ("teacher-sol", "teacher-astra"))
    receipt = {
        "status": "completed",
        "origin": "new",
        "budget_nusd": 2_000_000,
        "cost_nusd": 2_000_000,
        "usage": {"input_tokens": 400, "output_tokens": 60},
    }
    summary = reviews._totals(
        [receipt | {"model": SOL}, receipt | {"model": ASTRA}], models=(SOL, ASTRA)
    )
    assert set(summary["by_model"]) == {SOL, ASTRA}
    assert summary["by_model"][SOL]["input_tokens"] == 400
    assert summary["by_model"][ASTRA]["output_tokens"] == 60
    assert sum(item["cost_usd"] for item in summary["by_model"].values()) == summary["spent_usd"]
