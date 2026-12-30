# Detecção de Fraude em Cartão de Crédito

Projeto de detecção de fraude em transações reais de cartão de crédito (`creditcard.csv`), cobrindo exploração dos dados, tratamento de desbalanceamento, treinamento e comparação de modelos, ajuste de limiar/hiperparâmetros com `Pipeline` e `GridSearchCV` e explicabilidade com SHAP.

> O dataset (`creditcard.csv`) é carregado diretamente da URL oficial do TensorFlow (`https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`) durante a execução e **não** é enviado ao repositório por ultrapassar o limite de 100 MB do GitHub.

## 1. O Problema e o Desbalanceamento
A base possui `284.807` transações e `31` colunas (`Time`, `Amount`, `Class` e `V1`–`V28` via PCA), com `284.315` normais (`99,83%`) e `492` fraudes (`0,17%`). A acurácia engana nesse cenário, por isso o foco está em **recall**, **precisão** e **F1-score** da classe de fraude (`Class = 1`).

## 2. Preparação dos Dados
- Transformação `Amount_log1p = np.log1p(Amount)`.
- Padronização com `StandardScaler` (incluindo uso em `Pipeline` com `ColumnTransformer`).
- Divisão treino (`227.845`) e teste (`56.962`) com `stratify=y`.

## 3. Comparação entre os Modelos (Limiar 0.5)
| Modelo | Recall (Classe 1) | Precisão (Classe 1) | F1-Score (Classe 1) | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| XGBoost | `0.8469` | `0.5000` | `0.6288` | `0.9842` |
| Random Forest (`class_weight='balanced'`) | `0.7959` | `0.8966` | `0.8432` | `0.9573` |
| Regressão Logística (Baseline) | `0.6531` | `0.8312` | `0.7314` | `0.9595` |

## 4. Limiar de Decisão e Explicação com SHAP
- `GridSearchCV` (`scoring="recall"`) selecionou `max_depth=6` e `n_estimators=50` (recall médio na validação cruzada: `0.8426`).
- No pipeline ajustado, limiar `0.5` obteve recall `0.8878`, precisão `0.3258` e F1 `0.4767`; já o limiar `0.3` elevou o recall para `0.8980`, reduzindo a precisão para `0.0937` e o F1 para `0.1697`.
- As variáveis de maior importância no Random Forest foram `V14` (`0.3064`), `V10` (`0.1207`), `V17` (`0.0950`), `V4` (`0.0903`) e `V3` (`0.0881`).

## 5. O que Mudei em Relação ao que a Expert Fez
- Centralizei o fluxo em um único arquivo, usei grade reduzida no `GridSearchCV` para viabilizar a execução local e adicionei inspeção individual com SHAP (`waterfall_plot`).