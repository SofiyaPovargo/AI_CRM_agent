import requests
import json

class AmoAIClient:
    def __init__(self, api_key, base_url="https://amo-ai-challenge-1.up.railway.app/v1"):
        self.api_key = api_key
        self.base_url = base_url
        self.chat_endpoint = f"{base_url}/chat/completions"

    def send_message(self, model, message):
        """Отправляет сообщение и возвращает ответ AI"""
        
        headers = {
            "accept": "application/json",
            "x-litellm-api-key": self.api_key,
            "Content-Type": "application/json"
        }

        data = {
            "model": model,
            "messages": [{"role": "user", "content": message}]
        }

        try:
            response = requests.post(self.chat_endpoint, headers=headers, json=data)
            response.raise_for_status()  # Проверяет, не была ли ошибка HTTP
            return response.json()['choices'][0]['message']['content']
            
        except requests.exceptions.RequestException as e:
            return f"Ошибка при запросе к API: {e}"

# ИСПОЛЬЗОВАНИЕ
if __name__ == "__main__":
    # Инициализируем клиента с вашим ключом
    client = AmoAIClient(api_key="sk-UslJ1MzRoOAYN5zrDkKfoA")
    
    # Отправляем запрос и получаем ответ
    ai_response = client.send_message(
        model="gpt-4.1-mini",
        message="Привет! Сформулируй план для AI-ассистента в CRM."
    )
    
    print("Ответ AI-ассистента:")
    print(ai_response)