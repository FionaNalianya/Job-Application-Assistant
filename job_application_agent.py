
import os
import re
import uuid

import streamlit as st
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Job Application Assistant",
    page_icon="📝",
    layout="centered"
)

st.title("📝 Job Application Assistant")
st.write(
    "Welcome! I'm here to help you submit your application. "
    "Let's start by collecting your name, email address and skills."
)


# --------------------------------------------------
# 2. LOAD GOOGLE API KEY
# --------------------------------------------------

# Load environment variables from .env
load_dotenv()

# First, check the local environment variables
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# If not found, check Streamlit Cloud secrets
if not GOOGLE_API_KEY:
    try:
        GOOGLE_API_KEY = st.secrets["GOOGLE_API_KEY"]
    except (KeyError, FileNotFoundError):
        GOOGLE_API_KEY = None

# Stop if the API key is missing
if not GOOGLE_API_KEY:
    st.error(
        "Google API key is missing. "
        "Please configure it in your .env file or Streamlit secrets."
    )
    st.stop()

if not GOOGLE_API_KEY:
    st.error(
        "Google API key is missing. "
        "Please configure GOOGLE_API_KEY in your Streamlit secrets."
    )
    st.stop()


# --------------------------------------------------
# 3. INITIALIZE SESSION STATE
# --------------------------------------------------

if "application_info" not in st.session_state:
    st.session_state.application_info = {
        "name": None,
        "email": None,
        "skills": None
    }

if "messages" not in st.session_state:
    st.session_state.messages = []

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "memory" not in st.session_state:
    st.session_state.memory = InMemorySaver()


# --------------------------------------------------
# 4. CREATE APPLICATION TOOLS
# --------------------------------------------------

def create_application_tools(application_info):

    @tool
    def extract_application_info(text: str) -> str:
        """
        Extract the applicant's name, email address and skills
        from the user's message and save them.
        """

        response = []

        # Extract name
        name_match = re.search(
            r"(?:my name is|i am|i'm)\s+"
            r"([A-Za-z][A-Za-z'’-]*"
            r"(?:\s+[A-Za-z][A-Za-z'’-]*){0,4})",
            text,
            re.IGNORECASE
        )

        if name_match:
            application_info["name"] = name_match.group(1).strip()
            response.append("Name saved.")

        # Extract email
        email_match = re.search(
            r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b",
            text
        )

        if email_match:
            application_info["email"] = email_match.group(0)
            response.append("Email saved.")

        # Extract skills
        skills_match = re.search(
            r"(?:my skills are|skills are|my skills include|"
            r"skills include|i know|i can use|proficient in)"
            r"\s*[:\-]?\s*(.+)",
            text,
            re.IGNORECASE
        )

        if skills_match:
            application_info["skills"] = skills_match.group(1).strip()
            response.append("Skills saved.")

        if not response:
            return (
                "I couldn't identify any new information. "
                "Please provide your name, email or skills."
            )

        return " ".join(response)


    @tool
    def check_application_goal() -> str:
        """
        Check whether the applicant's name, email and skills
        have all been collected.
        """

        if all(application_info.values()):
            return (
                "APPLICATION COMPLETE! "
                f"Name: {application_info['name']}, "
                f"Email: {application_info['email']}, "
                f"Skills: {application_info['skills']}."
            )

        missing = [
            key for key, value in application_info.items()
            if not value
        ]

        return (
            "Application information is incomplete. "
            f"The following information is still needed: "
            f"{', '.join(missing)}."
        )

    return [
        extract_application_info,
        check_application_goal
    ]


# --------------------------------------------------
# 5. DEFINE SYSTEM PROMPT
# --------------------------------------------------

SYSTEM_PROMPT = """
You are a helpful Job Application Assistant.

Your responsibility is to collect three pieces of information:

1. Applicant's full name.
2. Applicant's email address.
3. Applicant's skills.

INSTRUCTIONS:

- Be friendly and conversational.
- Whenever the user provides new information, call
  extract_application_info.
- After extracting information, call check_application_goal.
- If information is missing, politely ask the user to provide
  the missing details.
- Do not repeatedly ask for information already provided.
- If the user provides multiple details in one message,
  extract all of them.
- Once all three details are collected, congratulate the user
  and confirm that their application information is complete.
- Do not invent or assume information.
- Keep your responses concise and conversational.
"""


# --------------------------------------------------
# 6. INITIALIZE GEMINI AGENT
# --------------------------------------------------

if "agent" not in st.session_state:

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=GOOGLE_API_KEY,
        temperature=0.3
    )

    tools = create_application_tools(
        st.session_state.application_info
    )

    st.session_state.agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        checkpointer=st.session_state.memory
    )


# --------------------------------------------------
# 7. DISPLAY APPLICATION PROGRESS
# --------------------------------------------------

st.subheader("Application Progress")

application_info = st.session_state.application_info

col1, col2, col3 = st.columns(3)

with col1:
    if application_info["name"]:
        st.success("✓ Name")
    else:
        st.info("○ Name")

with col2:
    if application_info["email"]:
        st.success("✓ Email")
    else:
        st.info("○ Email")

with col3:
    if application_info["skills"]:
        st.success("✓ Skills")
    else:
        st.info("○ Skills")


# --------------------------------------------------
# 8. DISPLAY CONVERSATION HISTORY
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# --------------------------------------------------
# 9. HANDLE USER INPUT
# --------------------------------------------------

application_complete = all(application_info.values())

if application_complete:

    st.success(
        "🎉 Your application information has been collected successfully!"
    )

    with st.expander("Review your application information"):
        st.write("**Full Name:**", application_info["name"])
        st.write("**Email:**", application_info["email"])
        st.write("**Skills:**", application_info["skills"])

    st.info("Thank you for using the Job Application Assistant.")

else:

    user_input = st.chat_input(
        "Enter your name, email or skills..."
    )

    if user_input:

        # Display user message
        st.session_state.messages.append({
            "role": "user",
            "content": user_input
        })

        with st.chat_message("user"):
            st.markdown(user_input)

        # Generate agent response
        with st.chat_message("assistant"):

            with st.spinner("Processing your information..."):

                try:

                    config = {
                        "configurable": {
                            "thread_id": st.session_state.thread_id
                        }
                    }

                    response = st.session_state.agent.invoke(
                        {
                            "messages": [
                                {
                                    "role": "user",
                                    "content": user_input
                                }
                            ]
                        },
                        config=config
                    )

                    bot_response = response["messages"][-1].content

                    # Handle different Gemini response formats
                    if isinstance(bot_response, list):
                        bot_response = "\n".join(
                            str(item.get("text", item))
                            if isinstance(item, dict)
                            else str(item)
                            for item in bot_response
                        )

                    st.markdown(bot_response)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": bot_response
                    })

                    # Refresh progress and completion status
                    st.rerun()

                except Exception as e:

                    st.error(
                        "Something went wrong while processing "
                        "your application. Please try again."
                    )

                    st.exception(e)


# --------------------------------------------------
# 10. RESET APPLICATION
# --------------------------------------------------

st.divider()

if st.button("Start a New Application", use_container_width=True):

    for key in [
        "application_info",
        "messages",
        "thread_id",
        "memory",
        "agent"
    ]:
        if key in st.session_state:
            del st.session_state[key]

    st.rerun()