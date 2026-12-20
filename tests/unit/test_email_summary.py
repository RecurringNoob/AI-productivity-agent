from src.supervisor import summarize_email_report


def r(*actions):
    return [{"email_id": f"e{i}", "action": a} for i, a in enumerate(actions)]


def test_empty_report():
    assert summarize_email_report([]) == "No emails to process."


def test_single_email_uses_singular():
    assert summarize_email_report(r("scheduled")) == (
        "Email triage complete: 1 email processed (1 scheduled)."
    )


def test_breakdown_is_ordered_and_human_readable():
    out = summarize_email_report(
        r("pending_review", "scheduled", "declined", "pending_review", "clarification_sent")
    )
    assert out == (
        "Email triage complete: 5 emails processed "
        "(1 scheduled, 1 declined (slot busy), 2 held for your review, 1 asked to clarify)."
    )


def test_unknown_actions_are_still_counted():
    assert "1 brand_new_action" in summarize_email_report(r("brand_new_action"))
