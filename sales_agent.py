import os
import requests
from dotenv import load_dotenv
import json
import re
from typing import Dict, Any

load_dotenv()

class SalesAgent:
    def __init__(self):
        self.api_key = os.getenv('API_KEY')
        self.model = os.getenv('MODEL', 'gpt-4.1-mini') 
        self.url = os.getenv('API_URL', 'https://amo-ai-challenge-1.up.railway.app/v1/chat/completions')
        
        self.headers = {
            "accept": "application/json",
            "x-litellm-api-key": self.api_key,
            "Content-Type": "application/json"
        }
        
        if not self.api_key:
            raise ValueError("API_KEY не найден в .env файле")

    def ask_ai(self, prompt: str, model: str = None) -> str:
        """Запрос к AI"""
        if model is None:
            model = self.model
            
        data = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.7,
            "max_tokens": 500
        }
        
        try:
            response = requests.post(self.url, headers=self.headers, json=data, timeout=30)
            response.raise_for_status()
            return response.json()['choices'][0]['message']['content']
        except Exception as e:
            return f"Ошибка: {str(e)}"
        
    def parse_deal_from_message(self, message: str, history: list = None) -> Dict[str, Any]:
        history_context = "\n".join(history) if history else "История диалога отсутствует."
        prompt = f"""
        На основе сообщения пользователя и истории диалога ниже, извлеки информацию о сделке.
        ИСТОРИЯ ДИАЛОГА:
        {history_context}

        СООБЩЕНИЕ ПОЛЬЗОВАТЕЛЯ:
        "{message}"

        Извлеки данные и верни ТОЛЬКО JSON без каких-либо пояснений. Формат:
        {{
            "client": "название компании",
            "industry": "сфера деятельности",
            "deal_essence": "суть сделки",
            "client_preferences": "предпочтения клиента",
            "client_objections": "возражения клиента",
            "our_preferences": "наши предпочтения",
            "our_objections": "наши возражения",
            "company_history": "история взаимодействия с компанией",
            "target_deal_types": "типы искомых сделок"
        }}
        Если информация не найдена, используй "Не указано".
        """
        try:
            response = self.ask_ai(prompt)
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                json_str = json_match.group()
                return json.loads(json_str)
            else:
                raise ValueError("AI не вернул валидный JSON.")
            
        except Exception as e:
            print(f"Ошибка парсинга: {e}")
            return {key: "Не указано" for key in [
                "client", "industry", "deal_essence", "client_preferences",
                "client_objections", "our_preferences", "our_objections",
                "company_history", "target_deal_types"
            ]}

    def check_missing_info(self, deal_info: Dict[str, Any]) -> str:
        critical_fields = ['client', 'deal_essence']
        missing = []

        for field in critical_fields:
            if deal_info.get(field) in [None, "Не указано", ""]:
                missing.append(field)
        if missing:
            questions = {
                'client': "С какой компанией ведем переговоры?",
                'deal_essence': "В чем суть предлагаемой сделки?"
            }
            return " ".join([questions[field] for field in missing])
        return ""
    
    def generate_analysis(self, deal_info: Dict[str, Any]) -> str:
        """Генерация анализа на основе собранной информации"""
        prompt = f"""
        Ты - AI-ассистент менеджера по продажам в CRM. Проанализируй сделку и предложи следующее лучшее действие.

        ДАННЫЕ СДЕЛКИ:
        - Клиент: {deal_info.get('client', 'Не указан')}
        - Сфера деятельности: {deal_info.get('industry', 'Не указана')}
        - Суть сделки: {deal_info.get('deal_essence', 'Не указана')}
        - Предпочтения клиента: {deal_info.get('client_preferences', 'Не указаны')}
        - Возражения клиента: {deal_info.get('client_objections', 'Не указаны')}
        - Наши предпочтения: {deal_info.get('our_preferences', 'Не указаны')}
        - Наши возражения: {deal_info.get('our_objections', 'Не указаны')}
        - История с компанией: {deal_info.get('company_history', 'Нет истории')}
        - Типы искомых сделок: {deal_info.get('target_deal_types', 'Не указаны')}

        **ВНИМАНИЕ: Не используй приветствия, благодарности и прощальные фразы. Переходи сразу к сути.**

        Дай ответ в формате:
        📊 АНАЛИЗ: [только анализ ситуации, без рекомендаций]
        🎯 РЕКОМЕНДАЦИЯ: [только конкретное действие, без анализа]
        💬 ТЕКСТ: [только готовый текст для письма/сообщения]

        Не добавляй ничего лишнего. Каждый раздел должен быть независимым.
        """
        return self.ask_ai(prompt)
    
    def generate_clarification_question(self, missing_info: str) -> str:
        prompt = f"""
        Ты помощник менеджера по продажам. Вежливо запроси у пользователя недостающую информацию.
        Недостающая информация: {missing_info}
        Верни только сам вопрос, без лишних пояснений.
        """
        return self.ask_ai(prompt)

    def is_meaningful_prompt(self, user_input: str) -> tuple[bool, str]:
        """Проверяет, является ли промпт осмысленным для анализа сделки"""
        # Быстрая эвристическая проверка
        if self._quick_heuristic_check(user_input) == False:
            return False, "Короткий или шаблонный текст"
        
        # Глубокая проверка через AI
        prompt = f"""
        Анализ текста на осмысленность для CRM системы продаж.
        
        Текст: "{user_input}"
        
        Критерии осмысленности:
        ✅ Содержит информацию о клиентах, сделках, переговорах
        ✅ Вопросы по продажам, возражениям, условиям
        ✅ Описание бизнес-ситуации
        ❌ Приветствия, прощания, благодарности
        ❌ Случайный текст или тестовые фразы
        ❌ Очень короткие или непонятные сообщения
        
        Ответь ТОЛЬКО JSON:
        {{
            "meaningful": true/false,
            "reason": "краткое обоснование"
        }}
        """
        
        try:
            response = self.ask_ai(prompt)
            import json
            result = json.loads(response)
            return result.get("meaningful", False), result.get("reason", "Не удалось определить")
        except:
            return self._heuristic_check(user_input), "Автоматическая проверка"

    def _quick_heuristic_check(self, user_input: str) -> bool:
        """Быстрая предварительная проверка"""
        text = user_input.strip().lower()
        
        # Очень короткие сообщения
        if len(text) < 4:
            return False
            
        # Шаблонные фразы
        templates = [
            "привет", "здравствуй", "добрый", "пока", "спасибо", 
            "хорошо", "ок", "да", "нет", "ага", "угу", "test",
            "тест", "проверка", "...", "??", "!!", "???"
        ]
        
        return not any(template in text for template in templates)

    def _heuristic_check(self, user_input: str) -> bool:
        """Эвристическая проверка осмысленности текста"""
        if len(user_input.strip()) < 5:
            return False
            
        meaningless_phrases = [
            "привет", "здравствуйте", "пока", "спасибо", "хорошо", 
            "ок", "да", "нет", "ага", "угу", "...", "??", "!!"
        ]
        
        user_input_lower = user_input.lower()
        for phrase in meaningless_phrases:
            if phrase in user_input_lower:
                return False
                
        # Проверяем наличие ключевых слов, связанных с продажами
        sales_keywords = [
            "клиент", "компания", "сделка", "продаж", "договор", 
            "заказ", "оплат", "цена", "скидк", "услов", "встреч",
            "переговоры", "возражен", "предложен", "коммерческ"
        ]
        
        for keyword in sales_keywords:
            if keyword in user_input_lower:
                return True
                
        return len(user_input.split()) > 3

    def analyze_deal_from_message(self, message: str) -> str:
        deal_data = self.parse_deal_from_message(message)
        return self.generate_analysis(deal_data)

if __name__ == "__main__":
    try:
        agent = SalesAgent()
        print("AI-агент для продаж запущен!")
        print("Введите описание сделки (или 'выход' для завершения):")
        while True:
            user_input = input("\n> ")
            if user_input.lower() in ['выход', 'exit', 'quit']:
                break
                
            if user_input.strip():
                print("\n" + "="*50)
                print("АНАЛИЗ СДЕЛКИ:")
                print("="*50)
                
                analysis = agent.analyze_deal_from_message(user_input)
                print(analysis)
    except Exception as e:
        print(f"Произошла ошибка: {e}")