# ==============================================================================
# Detecção de Fraude em Cartão de Crédito - Pipeline Completo (Arquivo Único)
# Base: https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv
# ==============================================================================

import subprocess
import sys
import warnings

warnings.filterwarnings("ignore")


def garantir_pacote(pacote, nome_importacao=None):
  modulo = nome_importacao or pacote
  try:
    __import__(modulo)
  except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pacote])


garantir_pacote("xgboost")
garantir_pacote("shap")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    auc,
    classification_report,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

URL_DADOS = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
RANDOM_STATE = 42

# ------------------------------------------------------------------------------
# 1. EXPLORAR
# ------------------------------------------------------------------------------
print("=== 1. EXPLORANDO OS DADOS ===")
df = pd.read_csv(URL_DADOS)

print("Dimensões (linhas, colunas):", df.shape)
print("\nPrimeiras 5 linhas:")
print(df.head())

print("\nProporção das classes (0 = normal, 1 = fraude):")
proporcao_classes = df["Class"].value_counts(normalize=True)
contagem_classes = df["Class"].value_counts()
print(
    pd.DataFrame({"quantidade": contagem_classes, "proporcao": proporcao_classes})
)

# ------------------------------------------------------------------------------
# 2. PREPARAR
# ------------------------------------------------------------------------------
print("\n=== 2. PREPARANDO OS DADOS ===")
df_prep = df.copy()
df_prep["Amount_log1p"] = np.log1p(df_prep["Amount"])

# Removemos 'Amount' original e mantemos 'Amount_log1p', 'Time' e V1..V28
X = df_prep.drop(columns=["Class", "Amount"])
y = df_prep["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

print(f"Treino: {X_train.shape[0]} linhas | Fraudes: {y_train.mean():.4%}")
print(f"Teste:  {X_test.shape[0]} linhas | Fraudes: {y_test.mean():.4%}")

# Padronização para modelos lineares / sensíveis à escala
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Cálculo do peso para o XGBoost (proporção negativos / positivos no treino)
pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

# ------------------------------------------------------------------------------
# 3. TREINAR E COMPARAR MODELOS
# ------------------------------------------------------------------------------
print("\n=== 3. TREINANDO MODELOS ===")
modelos = {
    "Regressao Logistica (Baseline)": (
        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        X_train_scaled,
        X_test_scaled,
    ),
    "Random Forest (class_weight='balanced')": (
        RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        X_train,
        X_test,
    ),
    "XGBoost": (
        XGBClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.1,
            scale_pos_weight=pos_weight,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        X_train,
        X_test,
    ),
}

resultados = []
probabilidades_teste = {}

for nome, (modelo, x_tr, x_te) in modelos.items():
  modelo.fit(x_tr, y_train)
  y_proba = modelo.predict_proba(x_te)[:, 1]
  y_pred = (y_proba >= 0.5).astype(int)

  probabilidades_teste[nome] = y_proba
  resultados.append({
      "Modelo": nome,
      "Recall (Classe 1)": recall_score(y_test, y_pred, pos_label=1),
      "Precisao (Classe 1)": precision_score(
          y_test, y_pred, pos_label=1, zero_division=0
      ),
      "F1 (Classe 1)": f1_score(y_test, y_pred, pos_label=1, zero_division=0),
      "ROC-AUC": roc_auc_score(y_test, y_proba),
  })

# ------------------------------------------------------------------------------
# 4. AVALIAR (CLASSIFICATION REPORT, CURVA ROC E CURVA PRECISION-RECALL)
# ------------------------------------------------------------------------------
print("\n=== 4. AVALIACAO (LIMIAR PADRAO 0.5) ===")
df_resultados = pd.DataFrame(resultados).sort_values(
    by="Recall (Classe 1)", ascending=False
)
print(df_resultados.to_string(index=False))

for nome, (modelo, _, x_te) in modelos.items():
  y_pred = (probabilidades_teste[nome] >= 0.5).astype(int)
  print(f"\n--- Classification Report: {nome} ---")
  print(classification_report(y_test, y_pred, digits=4))

# Gráficos: Curva ROC e Curva Precision-Recall
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for nome, y_proba in probabilidades_teste.items():
  fpr, tpr, _ = roc_curve(y_test, y_proba)
  roc_val = roc_auc_score(y_test, y_proba)
  axes[0].plot(fpr, tpr, label=f"{nome} (AUC={roc_val:.3f})")

  prec, rec, _ = precision_recall_curve(y_test, y_proba)
  pr_auc = auc(rec, prec)
  axes[1].plot(rec, prec, label=f"{nome} (AUC={pr_auc:.3f})")

axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
axes[0].set_title("Curva ROC")
axes[0].set_xlabel("Taxa de Falsos Positivos (FPR)")
axes[0].set_ylabel("Taxa de Verdadeiros Positivos / Recall (TPR)")
axes[0].legend(fontsize=8)

baseline_fraude = y_test.mean()
axes[1].axhline(
    baseline_fraude,
    color="k",
    linestyle="--",
    alpha=0.5,
    label=f"Baseline ({baseline_fraude:.4f})",
)
axes[1].set_title("Curva Precision-Recall (Classe 1)")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precisao")
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.show()

# ------------------------------------------------------------------------------
# 5. AJUSTE (PIPELINE, LIMIAR 0.3 E GRIDSEARCHCV COM FOCO EM RECALL)
# ------------------------------------------------------------------------------
print("\n=== 5. AJUSTE COM PIPELINE, LIMIAR 0.3 E GRIDSEARCHCV (RECALL) ===")

preprocessador = ColumnTransformer(
    transformers=[("num", StandardScaler(), X.columns.tolist())], remainder="drop"
)

pipeline_rf = Pipeline(
    steps=[
        ("prep", preprocessador),
        (
            "clf",
            RandomForestClassifier(
                class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE
            ),
        ),
    ]
)

param_grid = {
    "clf__n_estimators": [50, 100],
    "clf__max_depth": [6, 10],
}

cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=RANDOM_STATE)

grid_search = GridSearchCV(
    estimator=pipeline_rf,
    param_grid=param_grid,
    scoring="recall",
    cv=cv,
    n_jobs=2,
    verbose=1,
)

grid_search.fit(X_train, y_train)
melhor_pipeline = grid_search.best_estimator_

print("Melhores hiperparâmetros (otimizando recall):", grid_search.best_params_)
print(
    f"Melhor recall médio na validação cruzada: {grid_search.best_score_:.4f}"
)

proba_ajustado = melhor_pipeline.predict_proba(X_test)[:, 1]

for limiar in [0.5, 0.3]:
  pred_limiar = (proba_ajustado >= limiar).astype(int)
  print(
      f"\nLimiar {limiar:.1f} -> "
      f"Recall: {recall_score(y_test, pred_limiar):.4f} | "
      f"Precisão: {precision_score(y_test, pred_limiar, zero_division=0):.4f} | "
      f"F1: {f1_score(y_test, pred_limiar, zero_division=0):.4f}"
  )

# ------------------------------------------------------------------------------
# 6. EXPLIQUE (IMPORTÂNCIA GLOBAL E SHAP)
# ------------------------------------------------------------------------------
print("\n=== 6. EXPLICACAO DO MODELO (FEATURE IMPORTANCE & SHAP) ===")

modelo_rf_otimizado = melhor_pipeline.named_steps["clf"]
importancias = pd.Series(
    modelo_rf_otimizado.feature_importances_, index=X.columns
).sort_values(ascending=False)

print("Top 10 variáveis por importância no Random Forest:")
print(importancias.head(10))

# Amostra do conjunto de teste (padronizado pelo mesmo preprocessador do pipeline)
X_test_prep = pd.DataFrame(
    melhor_pipeline.named_steps["prep"].transform(X_test), columns=X.columns
)
amostra_shap = X_test_prep.sample(
    n=min(500, len(X_test_prep)), random_state=RANDOM_STATE
)

explainer = shap.TreeExplainer(modelo_rf_otimizado)
shap_values = explainer.shap_values(amostra_shap)

# Compatibilidade entre versões do SHAP (lista por classe ou array 3D)
if isinstance(shap_values, list):
  shap_fraude = shap_values[1]
elif hasattr(shap_values, "ndim") and shap_values.ndim == 3:
  shap_fraude = shap_values[:, :, 1]
else:
  shap_fraude = shap_values

print("\nGerando gráfico SHAP summary (classe de fraude)...")
shap.summary_plot(shap_fraude, amostra_shap, show=True)


# Avaliação explícita do melhor pipeline no limiar 0.3
pred_03 = (proba_ajustado >= 0.3).astype(int)
print("\n--- Classification Report do Melhor Pipeline (Limiar = 0.3) ---")
print(classification_report(y_test, pred_03, digits=4))

# Explicação de uma transação individual prevista como fraude (se houver alguma)
indices_fraude_predita = np.where(pred_03 == 1)[0]
if len(indices_fraude_predita) > 0:
  idx_exemplo = indices_fraude_predita[0]
  posicao_na_amostra = np.where(amostra_shap.index == X_test.index[idx_exemplo])[
      0
  ]

  if len(posicao_na_amostra) > 0:
    pos = posicao_na_amostra[0]
    base_val = explainer.expected_value
    if isinstance(base_val, (list, np.ndarray)):
      base_val = base_val[1] if len(np.atleast_1d(base_val)) > 1 else base_val[0]

    explicacao_local = shap.Explanation(
        values=shap_fraude[pos],
        base_values=base_val,
        data=amostra_shap.iloc[pos],
        feature_names=amostra_shap.columns.tolist(),
    )
    print(
        f"\nExplicando transação individual (índice original {X_test.index[idx_exemplo]}):"
    )
    shap.plots.waterfall(explicacao_local, show=True)