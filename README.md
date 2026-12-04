# AutoML Platform (LLM-Driven)

An LLM-powered AutoML platform designed for users from **non-IT and non-technical backgrounds**. Users describe their goal in a brief plain-language prompt and upload a related `.csv` dataset—the system interprets the intent, inspects the data, and selects/delivers a suitable pretrained model for the task.

> **Status:** Initial / Early Prototype Phase — Core architecture and workflow are actively under development.

---

## Overview

Building and choosing machine learning models traditionally requires technical expertise in data preprocessing, problem formulation, and model selection. This project bridges that gap by letting non-technical users state what they want to achieve in simple terms alongside a CSV dataset, automating the task interpretation and pretrained model recommendation/training pipeline.

### How It Works (Planned Workflow)
1. **Brief Task Description:** The user enters a short description of what they want to predict, classify, or analyze (e.g., *"Predict which customers might leave next month"* or *"Estimate house prices from these features"*).
2. **CSV Dataset Upload:** The user provides a `.csv` file corresponding to their use case.
3. **LLM Intent & Schema Understanding:** An LLM parses the user's goal and examines column names, data types, and sample rows to infer the task type (classification, regression, etc.) and target/feature mapping.
4. **Pretrained Model Selection & Output:** The platform selects or fine-tunes an appropriate pretrained model for the identified task and prepares it for inference or download.

---

## Current Features (Initial Phase)

- [ ] Plain-language problem statement intake for non-technical users
- [ ] CSV dataset ingestion and basic schema/summary inspection
- [ ] LLM-assisted task classification and target column inference
- [ ] Pretrained model selection/recommendation for the target task
- [ ] Evaluation summary and exportable model/predictions

---

## Tech Stack (Planned / In Progress)

- **Language:** Python
- **LLM Integration:** LLM APIs for task parsing, schema reasoning, and guidance
- **Data & ML:** Pandas, NumPy, Scikit-learn / PyTorch / Pretrained Model Hub
- **Interface:** Web / App UI (to be added as core pipeline stabilizes)

---

## Project Structure

```text
AutoML-Platform/
├── README.md
├── src/                  # Core pipeline, LLM task parser, data & model modules (upcoming)
├── experiments/          # Prototypes and test notebooks/scripts
└── sample_data/          # Example CSV files for testing
