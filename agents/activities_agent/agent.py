# agents/activities_agent/agent.py

from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from transformers import pipeline
from fastapi.responses import JSONResponse
from dotenv import load_dotenv
import httpx, os, json

# 🔹 Charger les variables d'environnement
load_dotenv()

HF_TOKEN = os.getenv("HUGGINGFACE_API_KEY")
RAPIDAPI_TRIPADVISOR_KEY = os.getenv("RAPIDAPI_TRIPADVISOR_KEY")
MODEL_NAME = "google/flan-t5-small"

# 🔹 Initialiser le modèle Hugging Face
generator = pipeline(
    "text-generation",
    model=MODEL_NAME,
    token=HF_TOKEN
)

def get_hf_response(prompt: str):
    result = generator(prompt, max_new_tokens=250)
    return result[0]["generated_text"]

# 🔹 Créer l’agent ADK
activities_agent = Agent(
    name="activities_agent",
    model=LiteLlm("huggingface/" + MODEL_NAME),
    description="Suggests interesting activities or attractions for a destination.",
    instruction=(
        "Given activity data, summarize and recommend the most interesting options "
        "for the user based on their preferences and budget."
    )
)

session_service = InMemorySessionService()
runner = Runner(
    agent=activities_agent,
    app_name="activities_app",
    session_service=session_service
)

USER_ID = "user_activities"
SESSION_ID = "session_activities"


# 🔹 Fonction principale
async def execute(request):
    """
    Fusion API TripAdvisor + Hugging Face LLM :
    - Récupère des activités touristiques depuis RapidAPI
    - Reformate la réponse en langage naturel
    """
    city = request.get("destination", "Paris")

    try:
        await session_service.create_session(
            app_name="activities_app",
            user_id=USER_ID,
            session_id=SESSION_ID
        )
    except Exception as e:
        if "already exists" in str(e).lower():
            print("⚠ Session déjà existante.")
        else:
            raise e

    # -----------------------
    # 🔹 Étape 1 : Appel API TripAdvisor
    # -----------------------
    url = "https://tripadvisor-com1.p.rapidapi.com/hotels/search?geoId=60763"
    headers = {
        "x-rapidapi-key": RAPIDAPI_TRIPADVISOR_KEY,
        "x-rapidapi-host": "tripadvisor-com1.p.rapidapi.com"
    }
    params = {"query": city}

    async with httpx.AsyncClient() as client:
        loc_response = await client.get(url, headers=headers, params=params)
        loc_data = loc_response.json()

    if "data" not in loc_data or not loc_data["data"]:
        return {"activities": f"❌ Aucune activité trouvée pour {city}."}

    geo_id = loc_data["data"][0]["geoId"]

    # Récupérer les attractions principales
    url_activities = "https://tripadvisor16.p.rapidapi.com/api/v1/attractions/searchAttractions"
    query = {"geoId": geo_id, "sort": "recommended", "page": "1", "language": "fr"}

    async with httpx.AsyncClient() as client:
        act_response = await client.get(url_activities, headers=headers, params=query)
        act_data = act_response.json()

    if "data" not in act_data or not act_data["data"]:
        return {"activities": f"Aucune activité disponible pour {city}."}

    # -----------------------
    # 🔹 Étape 2 : Préparer le texte pour le LLM
    # -----------------------
    activities_text = ""
    for item in act_data["data"][:5]:
        name = item.get("name", "Activité inconnue")
        rating = item.get("rating", "N/A")
        desc = item.get("description", "")
        activities_text += f"- {name} (note {rating}/5) : {desc}\n"

    # -----------------------
    # 🔹 Étape 3 : Reformulation par Hugging Face
    # -----------------------
    prompt = (
        f"Voici une liste d'activités à {city} :\n{activities_text}\n\n"
        "Rédige un court résumé convivial pour l’utilisateur, "
        "mettant en avant les meilleures activités selon les notes et la popularité. "
        "Ajoute une phrase finale encourageante."
    )

    try:
        response_text = get_hf_response(prompt)
        return JSONResponse(
            content={"activities": response_text},
            media_type="application/json; charset=utf-8"
        )
    except Exception as e:
        return {"activities": f"Erreur Hugging Face : {e}"}