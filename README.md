
# AttendWise

## Project Overview

AttendWise is an AI-based appointment no-show risk
assessment system developed as an academic simulation
of the OpenEMR appointment workflow.

The system uses gradient-boosted decision trees to
estimate the probability of a missed appointment.
A traditional rule-based method is available when
AI is unavailable or its result is uncertain.

## Group Members

- Maham Abdul Jabbar - FA23-BSE-049
- Mahreen Abbas - FA23-BSE-050

## Main Features

- AI-based no-show risk prediction
- Traditional rule-based risk assessment
- Input and output validation
- Automatic fallback mechanism
- Timeout handling
- Human review and feedback
- Appointment history
- SQLite database
- Inference logging

## Technologies

- Python
- Flask
- Pandas
- Scikit-learn
- Joblib
- SQLite
- HTML, CSS and JavaScript
- Ruff
- Pytest

## Dataset

Medical Appointment No Shows Dataset

https://www.kaggle.com/datasets/joniarroba/noshowappointments

Download the CSV file and place it inside:

data/KaggleV2-May-2016.csv

## Installation

Create a virtual environment:

    python -m venv venv

Activate it on Windows PowerShell:

    .\venv\Scripts\Activate.ps1

Install dependencies:

    python -m pip install -r requirements.txt

## Model Training

To regenerate the trained model:

    python ai/preprocess.py
    python ai/features.py
    python ai/train_model.py

## Run Application

    python app.py

Open the following address in a browser:

http://127.0.0.1:5000/

## Code Quality Checks

    ruff check ai core storage app.py
    ruff format --check ai core storage app.py

## Project Structure

- ai/ - Model training and AI adapter
- core/ - Business rules, validation and fallback
- storage/ - Database operations
- models/ - Trained AI model
- templates/ - User interface
- tests/ - Automated testing
- evaluation/ - Model evaluation
- evidence/ - Development evidence

## Safety and Limitations

AttendWise is an academic prototype and not a live
OpenEMR integration or a clinically validated system.

AI cannot automatically cancel appointments.
Human staff remain responsible for decisions.
Only demonstration data should be entered.

The prototype uses a simplified Flask and SQLite
architecture instead of the production PHP and
MySQL architecture proposed in earlier assignments.

## Assignment 4 Evaluation

Compares V0 (rules), V1 (tag a3-final) and V2 (tag a4-final) on 30 new cases.
Needs data/KaggleV2-May-2016.csv and a full Git clone, because V1 is read from Git history.

    python -m pip install pytest-playwright
    python -m playwright install chromium
    python -m pytest tests -v
    python -m evaluation.a4.make_test_set
    python -m evaluation.a4.compare --large

Plan and pass rule: evaluation/a4/CRITERIA.md
Results: evaluation/a4/results/ (results.csv and summary.md)
