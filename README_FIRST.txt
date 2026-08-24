TRAP FIXED ENGINE — 48-HOUR PROTOTYPE

1. Back up your existing trap_v2_engine folder.
2. Replace these seven files with the files in this folder:
   app.py
   config.py
   data_engine.py
   feature_engine.py
   ml_engine.py
   prioritization_engine.py
   risk_engine.py

3. Open PowerShell in the project folder.
4. Activate the existing virtual environment:
   .\.venv\Scripts\Activate.ps1

5. If the libraries are already installed, run:
   streamlit run app.py

   If they are not installed, run:
   pip install -r requirements.txt
   streamlit run app.py

WHAT CHANGED
- The Streamlit app now uses the modular TRAP engines instead of the old 55/45 rule+ML app.
- ML labels are generated independently of the engineering score.
- Confidence is kept separate from the model likelihood.
- Priority uses a service-risk interaction (likelihood × consequence), engineering condition, urgency and deterioration.
- The DGA deterioration calculation no longer double-counts dga_slope.
- Crew selection uses crew-hours, inspection effort, safety overrides, feeder grouping and proximity.
- Demo data includes coherent 12-month histories so deterioration is not based on unrelated snapshots.
- The UI clearly states that synthetic ML likelihood is not a field-validated failure probability.
