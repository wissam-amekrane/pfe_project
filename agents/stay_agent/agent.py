from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from transformers import pipeline
from fastapi.responses import JSONResponse
from dotenv import load_dotenv
import httpx, os, json

load_dotenv()

HF_TOKEN = os.getenv("HUGGINGFACE_API_KEY")
RAPIDAPI_BOOKING_KEY = os.getenv("RAPIDAPI_BOOKING_KEY")  
MODEL_NAME = "google/flan-t5-small"


generator = pipeline(
    "text-generation",
    model=MODEL_NAME,
    token=HF_TOKEN
)

def get_hf_response(prompt: str):
    """Génère une réponse fluide depuis Hugging Face."""
    result = generator(prompt, max_new_tokens=250)
    return result[0]["generated_text"]


stay_agent = Agent(
    name="stay_agent",
    model=LiteLlm("huggingface/" + MODEL_NAME),
    description="Suggests hotel options for a destination within a budget.",
    instruction=(
        "Given hotel data, summarize and recommend the best stays based on "
        "budget, location, and rating, in a friendly, readable style."
    )
)

session_service = InMemorySessionService()
runner = Runner(
    agent=stay_agent,
    app_name="stay_app",
    session_service=session_service
)

USER_ID = "user_stay"
SESSION_ID = "session_stay"


async def execute(request):
    """
    Fusion API + LLM :
    - Récupère des hôtels via l’API Booking (RapidAPI)
    - Reformate la réponse via Hugging Face
    """

    city = request.get("destination", "Paris")
    budget = request.get("budget", 150)
    checkin_date = request.get("start_date", "2025-12-10")
    checkout_date = request.get("end_date", "2025-12-12")

    try:
        await session_service.create_session(
            app_name="stay_app",
            user_id=USER_ID,
            session_id=SESSION_ID
        )
    except Exception as e:
        if "already exists" in str(e).lower():
            print("⚠ Session déjà existante, on continue.")
        else:
            raise e

   
    headers = {
        "x-rapidapi-key": RAPIDAPI_BOOKING_KEY, 
        "x-rapidapi-host": "booking-com15.p.rapidapi.com"
    }

    async with httpx.AsyncClient() as client:
        
        loc_url = "https://booking-com15.p.rapidapi.com/api/v1/meta/getLocations"
        params = {"name": city, "locale": "fr"}
        loc_response = await client.get(loc_url, headers=headers, params=params)
        loc_data = loc_response.json()

        # Vérification robuste de la réponse
        if not loc_data:
            return {"stays": f"❌ Impossible d'obtenir les informations de localisation pour {city}."}

        if not isinstance(loc_data, list):
            return {"stays": f"⚠ Réponse inattendue de l'API Booking pour {city}: {loc_data}"}

        if len(loc_data) == 0 or "dest_id" not in loc_data[0]:
            return {"stays": f"❌ Ville {city} non trouvée dans Booking.com. Réponse: {loc_data}"}

        dest_id = loc_data[0]["dest_id"]

        # 2️⃣ Rechercher les hôtels dans la ville
        hotel_url = "https://booking-com.p.rapidapi.com/v1/hotels/search"
        query = {
            "checkin_date": checkin_date,
            "checkout_date": checkout_date,
            "dest_type": "city",
            "dest_id": dest_id,
            "adults_number": 1,
            "order_by": "price",
            "filter_by_currency": "EUR",
            "locale": "fr",
            "units": "metric",
        }

        hotel_response = await client.get(hotel_url, headers=headers, params=query)
        hotels = hotel_response.json()

    # ============================================================
    # 🔹 Étape 2 : Formatage des résultats
    # ============================================================
    if "result" not in hotels:
        hotel_text = "Aucun hôtel trouvé."
    else:
        hotel_text = ""
        for h in hotels["result"][:5]:
            name = h["hotel_name"]
            price = h.get("min_total_price", 0)
            rating = h.get("review_score", "N/A")

            if price <= budget:
                hotel_text += f"- {name}, {price} €, note: {rating}/10\n"

        if hotel_text == "":
            hotel_text = "Aucun hôtel dans ton budget, mais voici quelques suggestions générales :\n"
            for h in hotels["result"][:3]:
                hotel_text += f"- {h['hotel_name']} ({h.get('min_total_price', '?')} €)\n"

    # ============================================================
    # 🔹 Étape 3 : Résumé avec le LLM
    # ============================================================
    prompt = (
        f"Voici une liste d'hôtels à {city} pour ton séjour du {checkin_date} au {checkout_date} :\n"
        f"{hotel_text}\n\n"
        "Résume ces options de manière claire et naturelle, "
        "en mettant en avant les meilleurs choix selon le prix et la note. "
        "Ajoute un petit conseil de voyage à la fin. "
        "Réponds uniquement en texte lisible."
    )

    try:
        response_text = get_hf_response(prompt)
        return JSONResponse(
            content={"stays": response_text},
            media_type="application/json; charset=utf-8"
        )
    except Exception as e:
        return {"stays": f"Erreur Hugging Face : {e}"}