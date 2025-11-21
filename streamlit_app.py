from __future__ import annotations

import os
from typing import Any, Dict, List

import streamlit as st
from dotenv import load_dotenv

import real_estate_agent as agent


load_dotenv()


st.set_page_config(page_title="Apartments.com Agent", layout="wide")


@st.cache_resource
def load_graph():
    return agent.build_graph()


def init_state() -> None:
    """Prime Streamlit session state with the agent's expected fields."""
    if "agent_state" not in st.session_state:
        st.session_state.agent_state = {
            "messages": [],
            "preferences": {},
            "persona_mode": agent.DEFAULT_PERSONA_MODE,
            "preferences_updated": False,
        }
    if "run_error" not in st.session_state:
        st.session_state.run_error = None


def reset_conversation() -> None:
    st.session_state.agent_state = {
        "messages": [],
        "preferences": {},
        "persona_mode": agent.DEFAULT_PERSONA_MODE,
        "preferences_updated": False,
    }
    st.session_state.run_error = None


def persona_label(key: str) -> str:
    if key in agent.PERSONAS:
        return agent.PERSONAS[key]["name"]
    return "Auto"


def format_price(listing: Dict[str, Any]) -> str:
    low, high = agent._extract_price_range(listing)
    if low and high:
        return f"${low:,} - ${high:,}"
    if low:
        return f"From ${low:,}"
    if high:
        return f"Up to ${high:,}"
    return "Price not listed"


def format_beds_baths(listing: Dict[str, Any]) -> str:
    beds, baths = agent._extract_beds_baths(listing)
    beds_text = f"{beds:g} bd" if beds else "N/A bd"
    baths_text = f"{baths:g} ba" if baths else "N/A ba"
    return f"{beds_text} / {baths_text}"


def render_listing_card(listing: Dict[str, Any], rank: int) -> None:
    about = listing.get("about") or {}
    title = about.get("title") or f"Listing {rank}"
    location = about.get("location") or "Location not provided"
    amenities = listing.get("amenities") or []
    amenity_titles: List[str] = []
    for item in amenities:
        amenity_titles.extend(item.get("amenities", [])[:3])
    nearby = listing.get("nearby_pois") or []
    features = about.get("Unique Features") or []
    url = listing.get("url")

    with st.container():
        header = f"{rank}. {title}"
        st.markdown(f"**{header}**")
        st.caption(location)

        meta_cols = st.columns(3)
        meta_cols[0].write(f"Price: {format_price(listing)}")
        meta_cols[1].write(f"Beds/Baths: {format_beds_baths(listing)}")
        meta_cols[2].write(f"Link: {url or 'N/A'}")

        if amenity_titles:
            st.write("Amenities:", ", ".join(amenity_titles[:6]))
        if features:
            st.write("Notable features:", ", ".join(features[:5]))
        if nearby:
            st.write("Nearby:", "; ".join(nearby[:3]))


def render_preferences_panel(prefs: Dict[str, Any]) -> None:
    if not prefs:
        st.info("No saved preferences yet. Tell the agent what you need.")
        return

    cols = st.columns(3)
    cols[0].write(f"City: {prefs.get('city') or '--'}")
    cols[1].write(f"State: {prefs.get('state') or '--'}")
    cols[2].write(f"Near me: {bool(prefs.get('near_me'))}")

    cols = st.columns(3)
    cols[0].write(f"Budget min: {prefs.get('min_rent') or '--'}")
    cols[1].write(f"Budget max: {prefs.get('max_rent') or '--'}")
    cols[2].write(f"Beds: {prefs.get('min_beds') or '--'} to {prefs.get('max_beds') or '--'}")

    cols = st.columns(3)
    cols[0].write(f"Baths: {prefs.get('min_baths') or '--'} to {prefs.get('max_baths') or '--'}")
    cols[1].write(f"Pet friendly: {bool(prefs.get('pet_friendly'))}")
    cols[2].write(f"Property type: {prefs.get('property_type') or '--'}")

    st.caption("Full preference payload")
    st.json(prefs)


def handle_user_message(user_text: str) -> Optional[str]:
    state = st.session_state.agent_state

    # Allow slash commands like /persona data
    command_reply = agent.handle_persona_command(state, user_text)
    if command_reply:
        st.session_state.agent_state = state
        return command_reply

    messages = state.get("messages") or []
    messages.append({"role": "user", "content": user_text})
    state["messages"] = messages

    graph = load_graph()
    new_state = graph.invoke(state)
    reply = new_state.get("reply") or "I did not catch that. Try again."
    new_state_messages = new_state.get("messages") or []
    new_state_messages.append({"role": "assistant", "content": reply})
    new_state["messages"] = new_state_messages

    st.session_state.agent_state = new_state
    return reply


def render_env_status() -> None:
    st.subheader("Keys loaded")
    apify_token = os.getenv("APIFY_API_TOKEN") or os.getenv("APIFY_TOKEN")
    status_map = {
        "OpenAI": bool(os.getenv("OPENAI_API_KEY")),
        "Apify": bool(apify_token),
        "Google Maps": bool(os.getenv("GOOGLE_MAPS_API_KEY")),
    }
    for label, present in status_map.items():
        status = "set" if present else "missing"
        st.write(f"{label}: {status}")


def main() -> None:
    init_state()
    state = st.session_state.agent_state

    with st.sidebar:
        st.header("Session controls")
        persona_options = ["auto", "naturalist", "data", "deal"]
        sidebar_persona = st.selectbox(
            "Persona",
            persona_options,
            index=persona_options.index(state.get("persona_mode", agent.DEFAULT_PERSONA_MODE)),
            format_func=persona_label,
        )
        if sidebar_persona != state.get("persona_mode"):
            state["persona_mode"] = sidebar_persona
            state_messages = state.get("messages") or []
            state_messages.append(
                {"role": "assistant", "content": f"Persona set to {persona_label(sidebar_persona)}."}
            )
            state["messages"] = state_messages
            st.session_state.agent_state = state

        st.button("Reset conversation", on_click=reset_conversation, use_container_width=True)
        render_env_status()

    st.title("Apartments.com Real Estate Agent")
    st.caption("LangGraph agent with Apify scraping and optional Google Maps enrichment.")

    user_input = st.chat_input("Tell me your city, budget, and dealbreakers...")
    if user_input:
        try:
            handle_user_message(user_input)
            st.session_state.run_error = None
        except Exception as exc:
            st.session_state.run_error = str(exc)
        state = st.session_state.agent_state

    if st.session_state.run_error:
        st.error(st.session_state.run_error)

    for msg in state.get("messages", []):
        role = msg.get("role", "assistant")
        with st.chat_message(role):
            st.write(msg.get("content", ""))

    st.subheader("Search context")
    if state.get("clarifying_questions"):
        st.info("The agent needs more details: " + " ".join(state["clarifying_questions"]))

    search_url = state.get("search_url")
    if search_url:
        st.write(f"Search URL: {search_url}")

    render_preferences_panel(state.get("preferences", {}))

    listings = state.get("ranked_listings") or state.get("enriched_listings") or state.get("listings")
    if listings:
        st.subheader("Top matches")
        for idx, listing in enumerate(listings[:5], start=1):
            render_listing_card(listing, idx)
    else:
        st.caption("No listings fetched yet. Share your location and budget to start a search.")


if __name__ == "__main__":
    main()
