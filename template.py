import os
from pathlib import Path
import logging

project_name = "supply_chain_risk_prediction"

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

list_of_files=[
    ".github/workflows/.gitkeep",
    f"src/{project_name}/__init__.py",
    f"src/{project_name}/components/__init__.py",
    f"src/{project_name}/components/data_ingestion.py",
    f"src/{project_name}/components/data_transformation.py", 
    f"src/{project_name}/components/model_trainer.py",
    f"src/{project_name}/components/model_evaluation.py",
    f"src/{project_name}/components/risk_predictor.py",
    f"src/{project_name}/utils/__init__.py",
    f"src/{project_name}/utils/common.py",
    f"src/{project_name}/utils/data_utils.py",
    f"src/{project_name}/utils/model_utils.py",
    f"src/{project_name}/config/__init__.py",
    f"src/{project_name}/config/configuration.py",
    f"src/{project_name}/pipelines/__init__.py",
    f"src/{project_name}/pipelines/training_pipeline.py",
    f"src/{project_name}/pipelines/prediction_pipeline.py",
    f"src/{project_name}/entity/__init__.py",
    f"src/{project_name}/entity/config_entity.py",
    f"src/{project_name}/entity/artifact_entity.py",
    f"src/{project_name}/parameters/__init__.py",
    f"src/{project_name}/constants/__init__.py",
    f"src/{project_name}/logging/__init__.py",
    f"src/{project_name}/models/__init__.py",
    f"src/{project_name}/models/risk_scorer.py",
    f"src/{project_name}/models/anomaly_detector.py",
    f"src/{project_name}/models/nlp_analyzer.py",
    f"src/{project_name}/models/geolocation_tagger.py",
    f"src/{project_name}/data/__init__.py",
    f"src/{project_name}/data/synthetic_data.py",
    f"src/{project_name}/data/data_loader.py",
    "config/config.yaml",
    "params.yaml",
    "app.py",
    "main.py",
    "Dockerfile",
    "requirements.txt",
    "setup.py",
    "artifacts/.gitkeep",
    "logs/.gitkeep",
    "research/trials.ipynb",
    "research/data_analysis.ipynb",
    "research/model_experiments.ipynb",
    "templates/index.html",
    "templates/results.html",
    "static/css/style.css",
    "static/js/main.js",
    ]

for filepath in list_of_files:
    filepaths=Path(filepath)
    filedir,filename = os.path.split(filepaths)

    if filedir != "":
        os.makedirs(filedir,exist_ok=True)
        logging.info(f"Creating directory: {filedir}")

    if not os.path.exists(filepaths) or os.path.getsize(filepaths)==0:
        with open(filepaths,'w') as f:
            pass
            logging.info(f"Creating file: {filepath}")

    else:
        logging.info(f"File already exists: {filepath} or is not empty.")