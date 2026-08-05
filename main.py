"""
Streamlit Frontend for a Retrieval-Augmented Generation (RAG) Chatbot

This file intentionally contains detailed comments.

The goal is not only to build a nice UI, but also to explain WHY each
piece of Streamlit code exists and what best practices are being followed.

Author: Refactored for modern Streamlit practices.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from backend.core import run_llm

# ==============================================================================
# PAGE CONFIGURATION
# ==============================================================================

# Streamlit requires set_page_config() to be called before almost anything else.
#
# It controls browser-level settings such as:
# - page title
# - favicon
# - layout
#
# "wide" generally provides a better experience for chatbot applications because
# responses and source documents have more horizontal space.
st.set_page_config(
    page_title="LangChain Documentation Helper",
    page_icon="🤖",
    layout="wide",
)


# ==============================================================================
# CONSTANTS
# ==============================================================================

WELCOME_MESSAGE = (
    "👋 Hello! Ask me anything about LangChain.\n\n"
    "I'll retrieve relevant documentation before generating my answer."
)

DEFAULT_TEMPERATURE = 0.0


# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================


def initialize_session() -> None:
    """
    Initialize Streamlit session state.

    Why does this exist?

    Streamlit reruns the ENTIRE script whenever the user interacts
    with the page.

    Without session_state, the chat history would disappear on every rerun.

    Think of session_state as temporary memory that survives reruns.
    """

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": WELCOME_MESSAGE,
                "sources": [],
            }
        ]


def clear_chat() -> None:
    """
    Reset the conversation.

    We keep this logic inside a function instead of writing it inline
    because button callbacks are easier to read when they call
    a well-named function.
    """

    st.session_state.messages = [
        {
            "role": "assistant",
            "content": WELCOME_MESSAGE,
            "sources": [],
        }
    ]


def format_sources(documents: list[Any] | None) -> list[str]:
    """
    Convert retrieved LangChain Documents into readable source strings.

    Why?

    A Document object contains:
        - page_content
        - metadata

    We normally don't want to display the raw Document object to users.
    Instead, we extract only the source information.

    This function is defensive because production systems should never assume
    metadata is always present.
    """

    if not documents:
        return []

    formatted_sources: list[str] = []

    for document in documents:
        metadata = getattr(document, "metadata", {}) or {}

        source = metadata.get("source")

        if source:
            formatted_sources.append(str(source))

    # Remove duplicates while preserving order.
    #
    # dict.fromkeys(...) is a common Python idiom for preserving insertion order.
    return list(dict.fromkeys(formatted_sources))


def display_sources(sources: list[str]) -> None:
    """
    Display retrieved document sources.

    Using an expander keeps the interface clean while still making citations
    available when users want them.
    """

    if not sources:
        return

    with st.expander(f"📚 Sources ({len(sources)})", expanded=False):
        for source in sources:
            st.markdown(f"- `{source}`")


# ==============================================================================
# SIDEBAR
# ==============================================================================

initialize_session()

with st.sidebar:
    st.title("⚙️ Settings")

    st.markdown("""
This frontend demonstrates a Retrieval-Augmented Generation (RAG)
workflow.

The backend is responsible for:

- Retrieval
- Prompt construction
- LLM invocation
""")

    st.divider()

    st.subheader("Conversation")

    # In many production chatbots these settings are useful.
    #
    # Even if the backend does not yet use them, exposing them now makes the UI
    # easy to extend later.
    #
    # # We disable editing because the current backend does not accept them.
    # st.slider(
    #     "Temperature",
    #     min_value=0.0,
    #     max_value=1.0,
    #     value=DEFAULT_TEMPERATURE,
    #     step=0.1,
    #     disabled=True,
    #     help="Currently controlled by the backend.",
    # )

    st.number_input(
        "Retrieved Documents",
        min_value=1,
        max_value=10,
        value=4,
        disabled=True,
        help="Currently configured inside the backend retriever.",
    )

    st.divider()

    if st.button(
        "🗑️ Clear Conversation",
        use_container_width=True,
        type="secondary",
    ):
        clear_chat()
        st.rerun()

    st.divider()

    assistant_messages = sum(
        1 for message in st.session_state.messages if message["role"] == "assistant"
    )

    user_messages = sum(
        1 for message in st.session_state.messages if message["role"] == "user"
    )

    st.caption("Session Statistics")

    col1, col2 = st.columns(2)

    col1.metric("User", user_messages)
    col2.metric("Assistant", assistant_messages)


# ==============================================================================
# MAIN PAGE
# ==============================================================================

st.title("🤖 LangChain Documentation Helper")

st.caption(
    "Ask questions about LangChain documentation. "
    "Relevant documentation will be retrieved before answering."
)

# ==============================================================================
# CHAT HISTORY
# ==============================================================================

# One of Streamlit's nicest APIs is chat_message().
#
# It automatically renders messages using chat bubbles.
#
# We simply replay everything stored inside session_state.
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        display_sources(message.get("sources", []))


# ==============================================================================
# USER INPUT
# ==============================================================================

user_prompt = st.chat_input("Ask a question about LangChain...")

if user_prompt:

    # Store the user's message FIRST.
    #
    # Why?
    #
    # If the app reruns unexpectedly after submission, the user's message is
    # already safely stored.
    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_prompt,
            "sources": [],
        }
    )

    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):

        # Streamlit's spinner provides immediate feedback.
        #
        # Without it, users may think the application froze while the backend
        # retrieves documents and calls the LLM.
        with st.spinner("Retrieving documentation and generating response..."):

            try:

                result = run_llm(user_prompt)

                # Defensive programming:
                #
                # Never assume backend data always exists or has the expected
                # shape.
                answer = (
                    str(result.get("answer", "")).strip() or "No answer was returned."
                )

                sources = format_sources(result.get("context"))

            except Exception as exc:

                # Friendly message for end users.
                st.error("Something went wrong while generating the response.")

                # Developers still benefit from seeing the traceback.
                #
                # During production you would usually log this instead of
                # exposing it to users.
                st.exception(exc)

                answer = "An unexpected error occurred while contacting the backend."

                sources = []

        st.markdown(answer)

        display_sources(sources)

    # Save the assistant response after it has been successfully rendered.
    #
    # This ensures that refreshing the page reproduces the conversation exactly.
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources,
        }
    )
