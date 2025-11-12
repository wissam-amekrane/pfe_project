from common.a2a_server import create_app
from .task_manager import run
import uvicorn
import webbrowser
import threading
import time
from fastapi.responses import RedirectResponse
from dotenv import load_dotenv

load_dotenv() 
app = create_app(agent=type("Agent", (), {"execute": run}))

@app.get("/", include_in_schema=False)
async def root():
    return RedirectResponse(url="/docs")

# Fonction pour ouvrir automatiquement le navigateur
def open_docs():
    time.sleep(1)  # attend que le serveur démarre
    webbrowser.open("http://127.0.0.1:8004/")

if __name__ == "__main__":
    # Lance le navigateur dans un thread séparé
    threading.Thread(target=open_docs).start()
    
    # Lancement du serveur
    uvicorn.run(app, host="127.0.0.1", port=8004, reload=True)