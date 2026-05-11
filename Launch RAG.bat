@echo off
echo Starting Rishi's Self-Healing RAG...
start "" streamlit run app.py --server.headless true
timeout /t 4 /nobreak > nul
start "" http://localhost:8501
