# Diagnóstico y clasificación médica con Machine Learning
### Estadio de la cirrosis hepática: KNN · Clustering jerárquico · SARSA

**Universidad del Valle — Tecnologías Emergentes I — LI22 Proyecto ML + Exposición**
**Autor:** Pari Siles Jhon Arnol
**Escenario asignado:** Diagnóstico y clasificación médica

---

## 1. Problema

La cirrosis hepática avanza por estadios. Detectar a tiempo que un paciente pasó a un estadio avanzado permite derivarlo
a hepatología antes de que sufra una descompensación grave. Este proyecto aplica tres enfoques de Machine Learning sobre
datos clínicos reales:

| Enfoque | Algoritmo | Pregunta que responde |
|---|---|---|
| Supervisado | **K-Nearest Neighbors (KNN)** | ¿En qué estadio (1, 2 o 3) está el paciente, según sus síntomas y resultados de laboratorio? |
| No supervisado | **Clustering jerárquico aglomerativo** | ¿Qué perfiles clínicos de pacientes existen, sin usar la etiqueta? |
| Refuerzo | **SARSA** | ¿Qué acción de seguimiento conviene cada mes (observar, laboratorio, evaluación completa o derivar)? |

## 2. Dataset

- **Nombre:** *Liver Cirrhosis Stage Classification*
- **Fuente:** Kaggle — https://www.kaggle.com/datasets/aadarshvelu/liver-cirrhosis-stage-classification
  (también en OpenML, id 46089).
- **Origen:** ampliación del estudio de la Clínica Mayo sobre cirrosis biliar primaria (1974–1984), publicado en el
  UCI Machine Learning Repository como *Cirrhosis Patient Survival Prediction* (id 878).
- **Tamaño:** 25 000 registros × 19 columnas (9 639 pacientes únicos después de eliminar duplicados).
- **Variable objetivo:** `Stage`, el estadio histológico de la cirrosis (1, 2, 3).

| Tipo | Variables |
|---|---|
| Numéricas (11) | N_Days, Age, Bilirubin, Cholesterol, Albumin, Copper, Alk_Phos, SGOT, Tryglicerides, Platelets, Prothrombin |
| Categóricas (8) | Status, Drug, Sex, Ascites, Hepatomegaly, Spiders, Edema, Stage |

Los datos están anonimizados: no contienen nombres ni identificadores personales.

## 3. Estructura del repositorio

```
REPOSITORIO-TI26-PARI/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/                 # dataset original sin modificar
│   └── processed/           # datos limpios y particiones train/test
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_supervised_model.ipynb       # KNN
│   ├── 04_unsupervised_model.ipynb     # Clustering jerárquico
│   ├── 05_reinforcement_learning.ipynb # SARSA
│   └── 06_model_comparison.ipynb
├── src/                     # código reutilizable (configuración, pipeline, entorno RL)
└── docs/
    ├── informe_final.pdf
    └── presentacion.pdf
```

## 4. Cómo ejecutar

```bash
git clone https://github.com/JhonArnolPariSiles/REPOSITORIO-TI26-PARI.git
cd REPOSITORIO-TI26-PARI
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

Hay que ejecutar los notebooks **en orden (01 → 06)**, porque cada uno usa los archivos que genera el anterior.
Todos los procesos aleatorios usan `random_state = 42`, así que los resultados son reproducibles.

## 5. Avance

- [x] Estructura del repositorio y dataset original
- [ ] 01 — Análisis exploratorio
- [ ] 02 — Preprocesamiento
- [ ] 03 — KNN
- [ ] 04 — Clustering jerárquico
- [ ] 05 — SARSA
- [ ] 06 — Comparación de modelos
- [ ] Informe final y presentación
