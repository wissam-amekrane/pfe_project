from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from amadeus import Client, ResponseError
from transformers import pipeline
from dotenv import load_dotenv
import os, json
from fastapi.responses import JSONResponse
# 🔹 Charger les variables d'environnement
load_dotenv()

HF_TOKEN = os.getenv("HUGGINGFACE_API_KEY")
AMADEUS_API_KEY = os.getenv("AMADEUS_API_KEY")
AMADEUS_API_SECRET = os.getenv("AMADEUS_API_SECRET")

MODEL_NAME = "google/flan-t5-small"

# 🔹 Initialisation du modèle Hugging Face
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


# 🔹 Création de l’agent ADK (structure logique seulement)
flight_agent = Agent(
    name="flight_agent",
    model=LiteLlm("huggingface/" + MODEL_NAME),
    description="Suggests realistic flight options for a destination.",
    instruction=(
        "Given flight data, generate a readable summary for the user "
        "with airline, departure time, price, and if the flight is direct or has layovers."
    )
)

session_service = InMemorySessionService()
runner = Runner(
     agent=flight_agent, 
     app_name="flight_app", 
     session_service=session_service
)

USER_ID = "user_flight"
SESSION_ID = "session_flight"


# 🔹 Fonction principale exécutée par l’agent
async def execute(request):
    """
    Fusion IA + API Amadeus :
    - Récupère des vols réels depuis Amadeus (sandbox gratuite)
    - Reformate la réponse grâce à Hugging Face (LLM)
    """

    origin = request.get("origin", "CDG")        # Paris
    destination = request.get("destination", "MAD")  # Madrid
    date = request.get("start_date", "2025-12-10")

    # 🔸 Créer une session ADK (si non existante)
    try:
        await session_service.create_session(
            app_name="flight_app",
            user_id=USER_ID,
            session_id=SESSION_ID
        )
    except Exception as e:
        if "already exists" in str(e).lower():
            print("⚠ Session déjà existante, on continue sans la recréer.")
        else:
            raise e

    # -----------------------
    # 🔹 Étape 1 : API Amadeus
    # -----------------------
    amadeus = Client(
        client_id=AMADEUS_API_KEY,
        client_secret=AMADEUS_API_SECRET
    )

    flight_text = ""
    try:
        response = amadeus.shopping.flight_offers_search.get(
            originLocationCode=origin,
            destinationLocationCode=destination,
            departureDate=date,
            adults=1,
            max=3
        )
        flight_data = response.data

        if not flight_data:
            flight_text = "Aucun vol trouvé."
        else:
            for f in flight_data:
                seg = f["itineraries"][0]["segments"][0]
                airline = seg["carrierCode"]
                dep = seg["departure"]["iataCode"]
                arr = seg["arrival"]["iataCode"]
                dep_time = seg["departure"]["at"]
                price = f["price"]["total"]
                flight_text += f"- {airline}: {dep}->{arr} à {dep_time}, {price}€\n"

    except ResponseError as e:
        print("Erreur Amadeus:", e)
        flight_text = "Erreur lors de la récupération des vols."

    # -----------------------
    # 🔹 Étape 2 : Reformater avec Hugging Face (LLM)
    # -----------------------
    prompt = (
        f"Voici les vols disponibles entre {origin} et {destination} pour le {date} :\n"
        f"{flight_text}\n\n"
        "Résume ces vols de manière naturelle et claire, "
        "avec les compagnies, les heures et les prix, "
        "et ajoute une phrase finale avec un conseil pour le voyageur."
        "Réponds uniquement en texte lisible, sans structure JSON."
    )

    try:
        response_text = get_hf_response(prompt)
        return JSONResponse(
            content={"flights": response_text},
            media_type="application/json; charset=utf-8"
        )
    except Exception as e:
        return {"flights": f"Erreur lors de la génération : {e}"}