from typing import Literal
from sales_agent import SalesAgent
from langgraph.graph import StateGraph, END

# Инициализируем агента
agent = SalesAgent()

def check_meaningful_node(state: dict):
    """Проверяет, является ли запрос осмысленным"""
    print("🤔 Проверяем осмысленность запроса...")
    user_input = state["user_input"]
    
    is_meaningful, reason = agent.is_meaningful_prompt(user_input)
    
    return {
        **state,
        "is_meaningful": is_meaningful,
        "clarification_prompt": "" if is_meaningful else "Пожалуйста, уточните информацию о сделке, клиенте или вашем вопросе. Чем больше деталей вы предоставите, тем точнее я смогу помочь с анализом.",
        "check_reason": reason
    }

def handle_meaningless_node(state: dict):
    """Обрабатывает бессмысленные запросы"""
    print("❌ Запрос неясен, запрашиваем уточнения...")
    return {
        **state,
        "ai_response": state.get("clarification_prompt", "Пожалуйста, уточните ваш вопрос.")
    }

def parse_message_node(state: dict):
    """Узел для парсинга сообщения пользователя"""
    print("🔍 Парсим сообщение...")
    user_input = state["user_input"]
    history = state.get("message_history", [])
    deal_info = agent.parse_deal_from_message(user_input, history)
    
    message_history = history + [f"Пользователь: {user_input}"]
    
    return {
        **state,
        "deal_info": deal_info,
        "message_history": message_history
    }

def check_info_node(state: dict):
    """Проверка, хватает ли информации для анализа"""
    print("✅ Проверяем информацию...")
    deal_info = state.get("deal_info", {})
    
    missing_info_str = agent.check_missing_info(deal_info)
    
    if missing_info_str:
        clarification = agent.generate_clarification_question(missing_info_str)
        return {
            **state,
            "missing_info": missing_info_str,
            "missing_prompt": clarification,
            "needs_clarification": True
        }
    else:
        return {
            **state,
            "missing_info": "",
            "missing_prompt": "",
            "needs_clarification": False
        }

def clarify_node(state: dict):
    """Узел для запроса уточняющей информации"""
    print("❓ Запрашиваем уточнения...")
    return {
        **state,
        "ai_response": state.get("missing_prompt", "")
    }

def analyze_deal_node(state: dict):
    """Узел для анализа сделки и генерации ответа"""
    print("📊 Анализируем сделку...")
    deal_info = state.get("deal_info", {})
    analysis = agent.generate_analysis(deal_info)

    return {
        **state,
        "ai_response": analysis
    }

def route_after_meaning_check(state: dict) -> Literal["handle_meaningless", "parse_message"]:
    """Маршрутизация после проверки осмысленности"""
    return "handle_meaningless" if not state.get("is_meaningful", True) else "parse_message"

def route_after_check(state: dict) -> Literal["clarify", "analyze"]:
    """Решаем, что делать после проверки информации"""
    return "clarify" if state.get("needs_clarification", False) else "analyze"

# Создаем граф
workflow = StateGraph(dict)

# Добавляем узлы
workflow.add_node("check_meaningful", check_meaningful_node)
workflow.add_node("handle_meaningless", handle_meaningless_node)
workflow.add_node("parse_message", parse_message_node)
workflow.add_node("check_info", check_info_node)
workflow.add_node("clarify", clarify_node)
workflow.add_node("analyze_deal", analyze_deal_node)

# Устанавливаем начальный узел
workflow.set_entry_point("check_meaningful")

# Добавляем связи
workflow.add_conditional_edges(
    "check_meaningful",
    route_after_meaning_check,
    {
        "handle_meaningless": "handle_meaningless",
        "parse_message": "parse_message"
    }
)

workflow.add_edge("handle_meaningless", END)
workflow.add_edge("parse_message", "check_info")

workflow.add_conditional_edges(
    "check_info",
    route_after_check,
    {
        "clarify": "clarify",
        "analyze": "analyze_deal"
    }
)

workflow.add_edge("clarify", END)
workflow.add_edge("analyze_deal", END)

app = workflow.compile()

def run_sales_agent(user_input: str, history: list = None):
    initial_state = {
        "user_input": user_input,
        "message_history": history or [],
        "deal_info": {},
        "missing_info": "",
        "missing_prompt": "",
        "needs_clarification": False,
        "is_meaningful": True,
        "clarification_prompt": "",
        "check_reason": "",
        "ai_response": ""
    }

    final_state = app.invoke(initial_state)
    return final_state.get("ai_response", ""), final_state.get("message_history", [])

# Тестовый запуск
if __name__ == "__main__":
    print("AI-агент запущен. Введите сообщение (или 'выход' для завершения):")
    history = []
    while True:
        user_input = input("\n> ")
        if user_input.lower() in ["выход", "exit", "quit"]:
            break

        ai_response, history = run_sales_agent(user_input, history)
        print("\n🤖 Ответ агента:")
        print(ai_response)