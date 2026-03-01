"""
NeuroFlow Backend - Modular ML API
Main application entry point
"""
from config import create_app
import os
from dotenv import load_dotenv

# Load environment variables from the local directory
load_dotenv(os.path.join(os.path.dirname(__file__), '.env'))


# Create Flask app with all blueprints registered
app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("FLASK_PORT", 5000))
    app.run(debug=True, host="0.0.0.0", port=port)
