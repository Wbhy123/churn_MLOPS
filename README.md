# Churn Prediction – MLOps avec Prefect

## Description

Ce projet consiste à mettre en place un pipeline MLOps pour un modèle de prédiction du Customer Churn, en utilisant Prefect pour l'orchestration et le suivi des différentes étapes du pipeline.

## Prefect – Flows

<img width="1595" height="651" alt="Prefect Flows" src="https://github.com/user-attachments/assets/32642129-2e01-4e4d-b705-675bfc91c528" />

## Prefect – Deployments

<img width="1591" height="753" alt="Prefect Deployments" src="https://github.com/user-attachments/assets/54be0108-f4dd-421d-844e-221aa6be40a7" />

## FastAPI – Déploiement du modèle

Le modèle entraîné est exposé via une API REST développée avec FastAPI. Elle charge le modèle sauvegardé et retourne une prédiction pour un client donné.

### FastAPI – Test de l'endpoint `/predict`
<img width="1580" height="651" alt="Capture d&#39;écran 2026-12-02 114216" src="https://github.com/user-attachments/assets/d0b629df-7af7-4585-9deb-260fda30b729" />

<img width="1582" height="787" alt="Capture d&#39;écran 2026-12-02 114237" src="https://github.com/user-attachments/assets/659b68d5-00c4-475c-b5f3-1a5df9c48324" />

<img width="1770" height="582" alt="Capture d&#39;écran 2026-12-02 114301" src="https://github.com/user-attachments/assets/76d681b5-1d93-4124-9966-4854dffcd623" />


## MLflow – Comparaison des modèles

Plusieurs modèles de classification ont été entraînés sur le même jeu de données avec le même découpage train/test, puis comparés dans MLflow.

### MLflow – Liste des runs

<img width="1180" height="511" alt="Capture d&#39;écran 2026-12-02 171612" src="https://github.com/user-attachments/assets/279fccd2-1553-4dd8-8012-61582e31b107" />


### MLflow – Comparaison des runs 

<img width="1130" height="726" alt="Capture d&#39;écran 2026-12-02 171500" src="https://github.com/user-attachments/assets/c00d8c93-34a6-4653-9b84-71ae8058800e" />


