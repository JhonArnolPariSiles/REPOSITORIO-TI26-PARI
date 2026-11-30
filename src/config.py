"""Configuración compartida del proyecto (rutas, variables y estilo de gráficos)."""
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "liver_cirrhosis.csv"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "docs" / "figures"
RESULTS = ROOT / "docs" / "results"
for _p in (PROCESSED, FIGURES, RESULTS):
    _p.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TARGET = "Stage"

# Variables numéricas de laboratorio (resultados clínicos)
LAB_VARS = ["Bilirubin", "Cholesterol", "Albumin", "Copper", "Alk_Phos",
            "SGOT", "Tryglicerides", "Platelets", "Prothrombin"]
# Variables con fuerte asimetría positiva -> transformación log1p
SKEWED_VARS = ["Bilirubin", "Cholesterol", "Copper", "Alk_Phos", "SGOT", "Tryglicerides"]
# Síntomas / signos clínicos (categóricas binarias u ordinales)
SYMPTOM_VARS = ["Ascites", "Hepatomegaly", "Spiders", "Edema"]
# Predictores usados por KNN y clustering: síntomas + laboratorio + demografía
FEATURES = ["Age_years", "Sex"] + SYMPTOM_VARS + LAB_VARS
# Variables de seguimiento (posteriores al diagnóstico): NO se usan como predictores
FOLLOWUP_VARS = ["N_Days", "Status", "Drug"]

STAGE_COLORS = {1: "#4C9F70", 2: "#E0A030", 3: "#C0392B"}

DESCRIPCION = {
    "N_Days": "Días entre el registro y el evento (muerte, trasplante o fin del estudio)",
    "Status": "Estado final: C = censurado, CL = censurado por trasplante, D = fallecido",
    "Drug": "Tratamiento asignado: D-penicillamine o Placebo",
    "Age": "Edad en días",
    "Sex": "Sexo: M / F",
    "Ascites": "Presencia de ascitis (Y/N)",
    "Hepatomegaly": "Presencia de hepatomegalia (Y/N)",
    "Spiders": "Presencia de arañas vasculares (Y/N)",
    "Edema": "N = sin edema; S = edema resuelto/sin diuréticos; Y = edema pese a diuréticos",
    "Bilirubin": "Bilirrubina sérica (mg/dl)",
    "Cholesterol": "Colesterol sérico (mg/dl)",
    "Albumin": "Albúmina (g/dl)",
    "Copper": "Cobre en orina (µg/día)",
    "Alk_Phos": "Fosfatasa alcalina (U/l)",
    "SGOT": "SGOT / AST (U/ml)",
    "Tryglicerides": "Triglicéridos (mg/dl)",
    "Platelets": "Plaquetas (x1000/ml)",
    "Prothrombin": "Tiempo de protrombina (s)",
    "Stage": "Estadio histológico de la cirrosis (1, 2, 3) — variable objetivo",
}


def set_style():
    sns.set_theme(style="whitegrid", context="notebook", palette="deep")
    plt.rcParams.update({"figure.dpi": 100, "axes.titleweight": "bold",
                         "axes.titlesize": 12, "figure.autolayout": False})


def savefig(fig, name):
    fig.savefig(FIGURES / f"{name}.png", dpi=150, bbox_inches="tight")
