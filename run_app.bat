@echo off
cd /d "%~dp0"
set "ENV_STREAMLIT=C:\Users\ail32\AppData\Local\anaconda3\envs\smart_waste\Scripts\streamlit.exe"
if exist "%ENV_STREAMLIT%" (
    "%ENV_STREAMLIT%" run app\streamlit_app.py %*
) else (
    echo smart_waste environment not found at %ENV_STREAMLIT%
    echo Activate your Python 3.11 environment and run: streamlit run app\streamlit_app.py
    pause
)
