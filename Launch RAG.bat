@echo off
title Rishi's Self-Healing RAG
echo.
echo  Starting Rishi's Self-Healing RAG...
echo.
start "" streamlit run app.py
timeout /t 3 /nobreak >nul
start "" http://localhost:8501
