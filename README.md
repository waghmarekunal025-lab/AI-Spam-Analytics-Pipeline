# 🚀 Asynchronous Enterprise Text Classification Inference Pipeline

A modern, decoupled, high-performance **Machine Learning and NLP Inference Microservice** designed to isolate malicious social engineering text patterns (SPAM) from secure communications (HAM) in real time. 

This project bridges pure data science with production software engineering by abstracting an optimized Natural Language Processing vector model behind a high-concurrency asynchronous API gateway.

---

## 🏛️ System Architecture & Data Flow

The architecture is built on a fully decoupled tier framework, completely separating user-interface event handling from statistical mathematical computation threads. This setup ensures that the frontend dashboard never locks up, freezes, or lags during heavy language parsing matrix routines.

```text
┌────────────────────────┐              ┌─────────────────────────┐              ┌─────────────────────────┐
│     FRONTEND LAYER     │              │    MIDDLEWARE GATEWAY   │              │  ANALYTICS ENGINE BRAIN │
│       index.html       │ ───[POST]──> │  FastAPI + Uvicorn ASGI │ ───[Inference]─>  spam_analytics_model   │
│  (Asynchronous Fetch)  │ <──[JSON]─── │   (Localhost Port 8000) │ <──[Calculations]  (TF-IDF + Naive Bayes)│
└────────────────────────┘              └─────────────────────────┘              └─────────────────────────┘