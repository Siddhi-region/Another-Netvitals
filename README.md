# NetVitals - early-warning review workflow (prototype)

Simulated data only. Alerts are prompts for caregiver review, not a diagnosis.

## Run on your computer (Windows)
1. Extract the zip. Open the extracted folder in File Explorer (you should see app.py inside).
2. Click the address bar of that window, type `powershell`, press Enter.
3. Run:
       py -m pip install -r requirements.txt
       py -m streamlit run app.py
4. The app opens at http://localhost:8501

## Deploy (Streamlit Community Cloud)
Upload everything in this folder to a public GitHub repo (app.py, requirements.txt, data/, .streamlit/),
then on share.streamlit.io choose the repo, branch `main`, main file `app.py`.

## Where the data comes from
The notebook NetVitals_Backend_Notebook.ipynb is the backend. Its last cell exports the files in data/.
