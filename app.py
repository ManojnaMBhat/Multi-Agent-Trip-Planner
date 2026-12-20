import streamlit as st

from graph import stream_trip_planner


st.set_page_config(
    page_title="AI Trip Planner",
    page_icon="🌍",
    layout="wide"
)

st.title("🌍 AI Multi-Agent Trip Planner")

st.caption(
    "Intelligent travel, accommodation and sightseeing recommendations."
)


if "messages" not in st.session_state:
    st.session_state.messages = []


with st.sidebar:

    st.header("AI Agents")

    st.write("🤖 Supervisor Agent")
    st.write("🚆 Travel Agent")
    st.write("🏨 Stay Agent")
    st.write("📍 Places Agent")

    st.divider()

    st.caption("GPT-6 Luna | Tavily")
    st.caption("LangChain | LangGraph")

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()


for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


query = st.chat_input("Where would you like to travel?")


if query:

    history = list(st.session_state.messages)

    st.session_state.messages.append({
        "role": "user",
        "content": query
    })

    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):

        try:

            result = ""
            selected = []
            completed = []

            with st.status(
                "Supervisor is understanding your request...",
                expanded=True
            ) as status:

                for update in stream_trip_planner(query, history):

                    for node, data in update.items():

                        if node == "supervisor":

                            selected = data.get(
                                "selected_agents", []
                            )

                            st.write("Supervisor completed")

                        elif node in ["travel", "stay", "places"]:

                            completed.append(node)

                            answer = data.get(
                                f"{node}_recommendations", ""
                            )

                            if answer.startswith(
                                f"{node.title()} Agent failed:"
                            ):
                                st.write(f"{node.title()} Agent failed")
                            else:
                                st.write(f"{node.title()} Agent completed")

                        elif node == "final":

                            result = data["final_response"]

                        remaining = [
                            name for name in selected
                            if name not in completed
                        ]

                        if node != "final":

                            label = (
                                f"{remaining[0].title()} Agent researching..."
                                if remaining
                                and not data.get("clarification")
                                else "Preparing final response..."
                            )

                            status.update(label=label)

                status.update(
                    label="Response ready",
                    state="complete",
                    expanded=False
                )

            result = result or "No response generated."

            st.markdown(result)

            st.session_state.messages.append({
                "role": "assistant",
                "content": result
            })

        except Exception as e:

            st.error(f"Execution failed: {e}")
