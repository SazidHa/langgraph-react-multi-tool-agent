from react_agent.tools import calculator, recommend_clothing


def test_calculator():
    assert calculator.invoke({"expression": "0.15 * 250 + sqrt(144)"}) == "49.5"


def test_calculator_rejects_code():
    result = calculator.invoke({"expression": "__import__('os').getcwd()"})
    assert result.startswith("Calculation error:")


def test_hot_weather_clothing():
    result = recommend_clothing.invoke({"weather": "Sunny, 31°C"})
    assert "sunscreen" in result


def test_rain_clothing():
    result = recommend_clothing.invoke({"weather": "Rain, 18°C"})
    assert "raincoat" in result
