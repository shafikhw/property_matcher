# Apartments.com Agent

A LangGraph-powered rental assistant that chats with you, builds Apartments.com search URLs, scrapes listings via an Apify actor, and (optionally) enriches them with nearby points of interest from Google Maps. It supports three personas plus auto-selection and can be used from the CLI or a Streamlit UI.

## Features
- Chat about preferences (city/state, budget, beds/baths, pets, amenities) and auto-generate Apartments.com search URLs.
- Three personas (or auto mode) from `persona_description.txt`: Neighborhood Naturalist, Data Whisperer, Deal Navigator.
- Scrapes results with your Apify actor and ranks/annotates top matches.
- Optional Google Maps enrichment to surface nearby POIs.
- Two entry points: CLI (`real_estate_agent.py`) and Streamlit app (`streamlit_app.py`).

## Requirements
- Python 3.10+ recommended.
- Install deps (adjust if you already have some):
  ```bash
  pip install -U streamlit python-dotenv openai langgraph apify-client googlemaps
  ```
  (`googlemaps` is only needed for POI enrichment.)

## Environment variables
Create a `.env` file in the project root with:
```env
OPENAI_API_KEY=sk-...
APIFY_API_TOKEN=your_apify_token   # or APIFY_TOKEN
GOOGLE_MAPS_API_KEY=optional_for_POIs
OPENAI_MODEL=gpt-4o-mini           # optional override
APIFY_ACTOR_ID=BvepfniODI2AixuNN   # optional override
```

## Run the Streamlit UI
```bash
streamlit run streamlit_app.py
```
What you get:
- Sidebar persona switcher and reset.
- Chat interface; type preferences like “2 bed in Austin under $2k, pet friendly”.
- `/persona data` (etc.) works as a command.
- Preferences, clarifying questions, search URL, and top listings are shown on the page.

## Run the CLI
```bash
python real_estate_agent.py
```
Pick a persona when prompted, chat in the terminal, and use `/persona naturalist|data|deal|auto` anytime.

## How it works
- `url_complex.py` encodes Apartments.com URL patterns for beds/baths/price/pets/amenities.
- `scraper.py` calls your Apify actor and returns listing dictionaries.
- `real_estate_agent.py` is the LangGraph workflow for preference extraction → URL build → scrape → optional maps enrichment → ranking → persona reply.
- `streamlit_app.py` is the UI wrapper for the agent state and chat.

## Demo
See `demo_link.txt` for a recorded walkthrough.
