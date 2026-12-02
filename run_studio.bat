@echo off
cd /d "%~dp0"
echo Starting MedProff Local Studio on http://localhost:8501 ...
python -m streamlit run app/studio.py --server.port 8501
pause
