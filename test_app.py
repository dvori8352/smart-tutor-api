from fastapi.testclient import TestClient
import main


class DummyMessage:
    def __init__(self, content: str):
        self.content = content


class DummyChoice:
    def __init__(self, content: str):
        self.message = DummyMessage(content)


class DummyResponse:
    def __init__(self, content: str):
        self.choices = [DummyChoice(content)]


def fake_create(model, messages, response_format=None):
    user_msg = messages[-1]["content"]

    if response_format == {"type": "json_object"}:
        if "print(" in user_msg:
            return DummyResponse(
                '{"score": 95, "feedback": "מעולה, מדויק.", "correct_answer": "print()"}'
            )
        return DummyResponse(
            '{"score": 60, "feedback": "חלקי.", "correct_answer": "השתמשי ב-for item in items:"}'
        )

    if "צור שאלת תרגול" in user_msg:
        return DummyResponse("כתבי פונקציה שמחזירה את המספר הגדול ברשימה.")

    return DummyResponse("בפייתון מדפיסים בעזרת print().")


def test_endpoints(monkeypatch):
    monkeypatch.setattr(main.client.chat.completions, "create", fake_create)
    client = TestClient(main.app)

    # 1. /ask
    r_ask = client.post("/ask", json={"question": "איך מדפיסים בפייתון?"})
    assert r_ask.status_code == 200
    assert "print" in r_ask.json()["answer"]

    # 2. /question
    r_q = client.post("/question", json={"topic": "לולאות", "difficulty": "קל"})
    assert r_q.status_code == 200
    assert len(r_q.json()["question"]) > 0

    # 3. /evaluate - ציון מעל 80 -> בלי correct_answer
    r_high = client.post("/evaluate", json={"question": "מה מדפיס?", "user_answer": "print('hi')"})
    assert r_high.status_code == 200
    assert r_high.json()["score"] > 80
    assert r_high.json()["correct_answer"] is None

    # 4. /evaluate - ציון 80 ומטה -> כולל correct_answer
    r_low = client.post("/evaluate", json={"question": "איך עוברת לולאה?", "user_answer": "לא יודעת"})
    assert r_low.status_code == 200
    assert r_low.json()["score"] <= 80
    assert r_low.json()["correct_answer"] is not None