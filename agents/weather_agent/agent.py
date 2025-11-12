from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
import os, json, httpx
from dotenv import load_dotenv

from transformers import pipeline

load_dotenv()


HF_TOKEN = os.getenv("HUGGINGFACE_API_KEY")  
MODEL_NAME = "google/flan-t5-small" 

generator = pipeline(
    "text-generation",
    model=MODEL_NAME,
    token=HF_TOKEN
)

def get_hf_response(prompt: str):
    """
    Fonction pour générer une réponse depuis Hugging Face.
    """
    result = generator(prompt, max_new_tokens=250)
    return result[0]["generated_text"]

weather_agent = Agent(
    name="weather_agent",
    model=LiteLlm("huggingface/" + MODEL_NAME), 
    description="Provides weather forecast for the destination using real API data.",
    instruction=(
        "Given a JSON weather report (temperature, humidity, and condition), "
        "summarize it in a friendly short forecast and give one tip for the traveler. "
        "Respond in JSON format with keys: 'temperature', 'condition', and 'tip'."
    )
)

session_service = InMemorySessionService()
runner = Runner(
    agent=weather_agent,
    app_name="weather_app",
    session_service=session_service
)

USER_ID = "user_weather"
SESSION_ID = "session_weather"

async def execute(request):
    """
    Combine les données réelles de l'API OpenWeather avec une reformulation
    par un modèle Hugging Face.
    """
    try:
       await session_service.create_session(
        app_name="weather_app",
        user_id=USER_ID,
        session_id=SESSION_ID
    )
    except Exception as e:
    # Si la session existe déjà, on l'ignore
       if "already exists" in str(e).lower():
        print("⚠ Session déjà existante, on continue sans la recréer.")
       else:
          raise e



    # Appel à l’API OpenWeather
    city = request["destination"]
    api_key = os.getenv("OPENWEATHER_API_KEY")
    if not api_key:
        return {"weather": "Erreur : clé OPENWEATHER_API_KEY manquante. Vérifie ton fichier .env."}

    url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric&lang=fr"

    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(url, timeout=10.0)
        data = response.json()
    except Exception as e:
        return {"weather": f"Erreur réseau : {e}"}

    if response.status_code != 200 or "main" not in data:
        return {"weather": f"Impossible d'obtenir la météo pour {city}. Réponse API : {data}"}

    temp = data["main"]["temp"]
    humidity = data["main"]["humidity"]
    condition = data["weather"][0]["description"]

    weather_data = {
        "temperature": f"{temp}°C",
        "humidity": f"{humidity}%",
        "condition": condition
    }

    prompt = (
    f"You are a weather assistant. The user is traveling to {city}.\n"
    f"Temperature: {temp}°C\n"
    f"Humidity: {humidity}%\n"
    f"Condition: {condition}\n\n"
    "Provide a short weather summary and a travel tip, "
    "and return it ONLY in JSON with keys 'temperature', 'condition', and 'tip'."
)



    try:
        response_text = get_hf_response(prompt)
        parsed = json.loads(response_text)
        return {"weather": parsed}
    except json.JSONDecodeError:
        # Si le modèle renvoie du texte non JSON
        return {"weather": {"raw_response": response_text}}