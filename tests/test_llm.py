from llm import get_llm


def test_tools_and_temperature_are_sent_without_reasoning():
    """gpt-6-luna rejects tools and temperature when reasoning is on."""
    request = get_llm()._get_request_payload("Hi")
    assert request["model"] == "gpt-6-luna"
    assert request["reasoning_effort"] == "none"
    assert request["temperature"] == 0
