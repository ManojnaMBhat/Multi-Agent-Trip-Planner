# Multi-Agent Trip Planner

An AI-powered travel planning application that provides transportation, accommodation and sightseeing recommendations through a multi-agent architecture.

## Features

- Travel Agent – compares transportation modes, routes, costs and duration.
- Stay Agent – recommends hotels based on budget, ratings and reviews.
- Places Agent – recommends tourist attractions and sightseeing itineraries.
- Supervisor Agent – dynamically routes requests and coordinates agents.
- Real-time web search and multi-turn conversational memory.

## Tech Stack

Python, LangChain, LangGraph, OpenAI API, Tavily, Streamlit and DeepEval.

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure `OPENAI_API_KEY` and `TAVILY_API_KEY` in the `.env` file.

Run the application:

```bash
streamlit run app.py
```