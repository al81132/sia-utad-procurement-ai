"""
Treino do modelo de risco de fraude (is_fraude) do SIA Procurement AI.

Uso (a partir da raiz do repositório, com o .venv ativo):
    python -m ml.train_model

Passos:
 1. Lê data/raw/compras_historicas.csv.
 2. Recalcula as janelas de 48h a partir dos dados brutos (ml/features.py), tal como o
    backend faz em tempo real, e constrói as features.
 3. Divide o histórico em treino (80% mais antigo) e teste (20% mais recente) — divisão
    TEMPORAL, para simular o uso real: treinar com o passado e avaliar com o futuro.
 4. Compara 3 modelos candidatos com validação cruzada estratificada (5 folds) no treino
    e escolhe, entre os que cumprem falsos positivos < 15%, o de maior F1 ao limiar de 30%
    (equilíbrio entre fraudes detetadas e alertas falsos na fila do auditor).
 5. Avalia o modelo escolhido no conjunto de teste ao limiar de negócio (30%) e verifica
    a restrição de qualidade do Plano do SI: Falsos Positivos < 15%.
 6. Compara com a heurística temporária HEURISTICA_V01 (baseline).
 7. Exporta:
      ml/models/modelo_risco.joblib   -> modelo + metadados usados pela inferência
      ml/models/metricas.json         -> métricas de avaliação (evidência para o relatório)
      ml/models/MODEL_CARD.md         -> ficha do modelo (resumo legível)
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import (
    DESCRICAO_FEATURES,
    FEATURES,
    TETO_AUTO_APROVACAO,
    calcular_janelas_48h,
    calcular_medianas_categoria,
    matriz_features,
)

RAIZ = Path(__file__).resolve().parent.parent
CAMINHO_DADOS = RAIZ / "data" / "raw" / "compras_historicas.csv"
PASTA_MODELOS = Path(__file__).resolve().parent / "models"

VERSAO = "V1.0"
SIGLAS = {"RandomForest": "RF", "HistGradientBoosting": "HGB", "LogisticRegression": "LOGREG"}
LIMIAR_RISCO = 0.30          # limiar de negócio do Plano do SI (score >= 30% => exceção)
MAX_FALSOS_POSITIVOS = 0.15  # métrica de qualidade de IA do Plano do SI
PROPORCAO_TESTE = 0.20
SEMENTE = 42


def candidatos() -> dict:
    # Sem class_weight="balanced": assim a probabilidade prevista mantém a escala real
    # (~12% de fraudes) e o limiar de negócio de 30% tem significado direto. Com pesos
    # balanceados as probabilidades ficavam inflacionadas e ~50% dos alertas eram falsos.
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=5,
            random_state=SEMENTE, n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_depth=4, learning_rate=0.08, max_iter=200,
            random_state=SEMENTE,
        ),
        "LogisticRegression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, random_state=SEMENTE),
        ),
    }


def metricas_classificacao(y_true, proba, limiar: float) -> dict:
    pred = (proba >= limiar).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    sinalizados = tp + fp
    return {
        "limiar": limiar,
        "matriz_confusao": {"VN": int(tn), "FP": int(fp), "FN": int(fn), "VP": int(tp)},
        # Taxa de falsos positivos: % de pedidos legítimos enviados indevidamente ao auditor
        "taxa_falsos_positivos_FPR": round(fp / (fp + tn), 4) if (fp + tn) else 0.0,
        # % de alertas na fila do auditor que afinal eram legítimos (1 - precisão)
        "falsos_alertas_na_fila_FDR": round(fp / sinalizados, 4) if sinalizados else 0.0,
        "precisao": round(precision_score(y_true, pred, zero_division=0), 4),
        "recall_detecao_fraude": round(recall_score(y_true, pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_true, proba), 4),
        "pr_auc": round(average_precision_score(y_true, proba), 4),
    }


def score_heuristica_v01(df: pd.DataFrame) -> np.ndarray:
    """Reproduz a heurística temporária do backend (HEURISTICA_V01) para comparação."""
    score = 10.0 + 45.0 * df["pedidos_mesmo_nif_48h"].to_numpy()
    fracion = (df["total_acumulado_nif_48h"] >= TETO_AUTO_APROVACAO) & (df["valor"] < TETO_AUTO_APROVACAO)
    score = score + 25.0 * fracion.to_numpy()
    return np.minimum(score, 99.0) / 100.0


def taxa_stp(df_teste: pd.DataFrame, proba: np.ndarray, limiar: float) -> float:
    """% de pedidos que seriam auto-aprovados (score < limiar E valor < teto)."""
    auto = (proba < limiar) & (df_teste["valor"].to_numpy() < TETO_AUTO_APROVACAO)
    return round(float(auto.mean()), 4)


def main() -> int:
    print(f"[1/6] A ler {CAMINHO_DADOS.relative_to(RAIZ)}")
    bruto = pd.read_csv(CAMINHO_DADOS)

    print("[2/6] A recalcular janelas de 48h e a construir features")
    df = calcular_janelas_48h(bruto)  # ordenado por data_hora
    corte = int(len(df) * (1 - PROPORCAO_TESTE))
    treino, teste = df.iloc[:corte].copy(), df.iloc[corte:].copy()

    # medianas só com o treino (evita fuga de informação do teste)
    medianas = calcular_medianas_categoria(treino)
    X_tr, y_tr = matriz_features(treino, medianas), treino["is_fraude"].to_numpy()
    X_te, y_te = matriz_features(teste, medianas), teste["is_fraude"].to_numpy()
    print(f"      treino: {len(treino)} pedidos ({y_tr.sum()} fraudes) | "
          f"teste: {len(teste)} pedidos ({y_te.sum()} fraudes)")

    print("[3/6] Validação cruzada (5 folds) dos modelos candidatos")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMENTE)
    comparacao = {}
    for nome, modelo in candidatos().items():
        proba_cv = cross_val_predict(modelo, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
        comparacao[nome] = metricas_classificacao(y_tr, proba_cv, LIMIAR_RISCO)
        m = comparacao[nome]
        print(f"      {nome:22s} F1={m['f1']:.3f}  PR-AUC={m['pr_auc']:.3f}  "
              f"FPR={m['taxa_falsos_positivos_FPR']:.3f}  Recall={m['recall_detecao_fraude']:.3f}")

    # escolhe o melhor F1 (limiar 30%) entre os que cumprem FPR < 15% na validação cruzada
    validos = {k: v for k, v in comparacao.items() if v["taxa_falsos_positivos_FPR"] < MAX_FALSOS_POSITIVOS}
    escolhido = max(validos or comparacao, key=lambda k: comparacao[k]["f1"])
    versao_modelo = f"{SIGLAS[escolhido]}_{VERSAO}"
    print(f"      -> modelo escolhido: {escolhido} ({versao_modelo})")

    print("[4/6] A treinar o modelo final com todo o conjunto de treino")
    modelo = candidatos()[escolhido].fit(X_tr, y_tr)
    proba_te = modelo.predict_proba(X_te)[:, 1]
    met_teste = metricas_classificacao(y_te, proba_te, LIMIAR_RISCO)

    # baseline: heurística v0.1 avaliada nos mesmos pedidos de teste
    met_heuristica = metricas_classificacao(y_te, score_heuristica_v01(teste), LIMIAR_RISCO)

    # sensibilidade ao limiar (para a AI Governance Sheet)
    sensibilidade = [
        {k: v for k, v in metricas_classificacao(y_te, proba_te, l).items() if k != "matriz_confusao"}
        | {"taxa_stp": taxa_stp(teste, proba_te, l)}
        for l in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
    ]

    # deteção por posição na cadeia de fracionamento (1.º, 2.º, 3.º pedido)
    teste_aux = teste.assign(proba=proba_te, retido=(proba_te >= LIMIAR_RISCO).astype(int))
    fraudes = teste_aux[teste_aux["is_fraude"] == 1]
    por_posicao = (
        fraudes.groupby(fraudes["pedidos_mesmo_req_nif_48h"].clip(upper=2))["retido"]
        .agg(["count", "mean"]).round(4)
        .rename(index={0: "1.º pedido da cadeia", 1: "2.º pedido", 2: "3.º pedido ou seguinte"})
    )

    # importância global: impurity (árvores) ou |coeficiente| padronizado normalizado (regressão)
    if hasattr(modelo, "feature_importances_"):
        bruto_imp = np.asarray(modelo.feature_importances_, dtype=float)
    elif hasattr(modelo, "steps"):
        bruto_imp = np.abs(modelo.steps[-1][1].coef_[0])
    else:
        bruto_imp = np.zeros(len(FEATURES))
    if bruto_imp.sum() > 0:
        bruto_imp = bruto_imp / bruto_imp.sum()
    importancias = dict(sorted(
        zip(FEATURES, np.round(bruto_imp, 4).tolist()), key=lambda kv: kv[1], reverse=True))

    cumpre = met_teste["taxa_falsos_positivos_FPR"] < MAX_FALSOS_POSITIVOS
    print("[5/6] Resultados no conjunto de teste (limiar 30%)")
    print(f"      Matriz de confusão: {met_teste['matriz_confusao']}")
    print(f"      Falsos positivos (FPR): {met_teste['taxa_falsos_positivos_FPR']:.1%} "
          f"-> {'CUMPRE' if cumpre else 'NÃO CUMPRE'} a meta < {MAX_FALSOS_POSITIVOS:.0%}")
    print(f"      Falsos alertas na fila (FDR): {met_teste['falsos_alertas_na_fila_FDR']:.1%}")
    print(f"      Recall (fraudes detetadas): {met_teste['recall_detecao_fraude']:.1%} | "
          f"Precisão: {met_teste['precisao']:.1%} | ROC-AUC: {met_teste['roc_auc']:.3f}")
    print(f"      Heurística v0.1: FPR={met_heuristica['taxa_falsos_positivos_FPR']:.1%} "
          f"Recall={met_heuristica['recall_detecao_fraude']:.1%}")

    # perfil de referência de um pedido "normal" (usado na explicabilidade por oclusão)
    referencia = X_tr[y_tr == 0].median().to_dict()
    referencia = {k: float(v) for k, v in referencia.items()}

    PASTA_MODELOS.mkdir(parents=True, exist_ok=True)
    agora = datetime.now(timezone.utc).isoformat(timespec="seconds")
    metricas = {
        "versao_modelo": versao_modelo,
        "algoritmo": escolhido,
        "data_treino_utc": agora,
        "scikit_learn": sklearn.__version__,
        "dados": {
            "ficheiro": str(CAMINHO_DADOS.relative_to(RAIZ)).replace("\\", "/"),
            "total": int(len(df)),
            "fraudes": int(df["is_fraude"].sum()),
            "divisao": "temporal 80/20 (treino = mais antigo, teste = mais recente)",
            "treino": {"pedidos": int(len(treino)), "fraudes": int(y_tr.sum()),
                       "de": str(treino["data_hora"].min()), "ate": str(treino["data_hora"].max())},
            "teste": {"pedidos": int(len(teste)), "fraudes": int(y_te.sum()),
                      "de": str(teste["data_hora"].min()), "ate": str(teste["data_hora"].max())},
        },
        "features": {f: DESCRICAO_FEATURES[f] for f in FEATURES},
        "limiar_risco": LIMIAR_RISCO,
        "meta_falsos_positivos": MAX_FALSOS_POSITIVOS,
        "cumpre_meta_falsos_positivos": bool(cumpre),
        "validacao_cruzada_treino": comparacao,
        "teste": met_teste,
        "teste_taxa_stp": taxa_stp(teste, proba_te, LIMIAR_RISCO),
        "baseline_heuristica_v01_teste": met_heuristica,
        "baseline_heuristica_v01_taxa_stp": taxa_stp(teste, score_heuristica_v01(teste), LIMIAR_RISCO),
        "sensibilidade_limiar_teste": sensibilidade,
        "recall_por_posicao_cadeia": {
            str(i): {"fraudes": int(r["count"]), "detetadas_pct": float(r["mean"])}
            for i, r in por_posicao.iterrows()
        },
        "importancia_features": importancias,
    }
    if hasattr(modelo, "steps"):  # regressão logística: coeficientes (escala padronizada)
        metricas["coeficientes_padronizados"] = dict(zip(
            FEATURES, np.round(modelo.steps[-1][1].coef_[0], 4).tolist()))

    artefacto = {
        "modelo": modelo,
        "features": FEATURES,
        "referencia": referencia,
        "medianas_categoria": medianas,
        "versao": versao_modelo,
        "limiar_risco": LIMIAR_RISCO,
        "metricas_resumo": {
            "fpr": met_teste["taxa_falsos_positivos_FPR"],
            "recall": met_teste["recall_detecao_fraude"],
            "precisao": met_teste["precisao"],
            "roc_auc": met_teste["roc_auc"],
            "data_treino_utc": agora,
        },
    }

    print("[6/6] A exportar artefactos para ml/models/")
    joblib.dump(artefacto, PASTA_MODELOS / "modelo_risco.joblib")
    (PASTA_MODELOS / "metricas.json").write_text(
        json.dumps(metricas, indent=2, ensure_ascii=False), encoding="utf-8")
    (PASTA_MODELOS / "MODEL_CARD.md").write_text(model_card(metricas), encoding="utf-8")
    print("      modelo_risco.joblib | metricas.json | MODEL_CARD.md")

    return 0 if cumpre else 1


def model_card(m: dict) -> str:
    t, h, mc = m["teste"], m["baseline_heuristica_v01_teste"], m["teste"]["matriz_confusao"]
    pct = lambda v: f"{v * 100:.1f}%"
    linhas_feat = "\n".join(f"| `{k}` | {v} |" for k, v in m["features"].items())
    linhas_imp = "\n".join(f"| `{k}` | {v:.3f} |" for k, v in m["importancia_features"].items())
    linhas_cv = "\n".join(
        f"| {n} | {v['f1']:.3f} | {v['pr_auc']:.3f} | {v['roc_auc']:.3f} | {pct(v['taxa_falsos_positivos_FPR'])} | "
        f"{pct(v['recall_detecao_fraude'])} |" for n, v in m["validacao_cruzada_treino"].items())
    linhas_sens = "\n".join(
        f"| {int(s['limiar'] * 100)}% | {pct(s['taxa_falsos_positivos_FPR'])} | "
        f"{pct(s['recall_detecao_fraude'])} | {pct(s['precisao'])} | {pct(s['taxa_stp'])} |"
        for s in m["sensibilidade_limiar_teste"])
    linhas_pos = "\n".join(
        f"| {k} | {v['fraudes']} | {pct(v['detetadas_pct'])} |"
        for k, v in m["recall_por_posicao_cadeia"].items())
    return f"""# Model Card — {m['versao_modelo']}

Gerado automaticamente por `python -m ml.train_model` em {m['data_treino_utc']} (scikit-learn {m['scikit_learn']}).

## Finalidade
Estimar a probabilidade (0–100%) de um pedido de compra ser **fracionamento de fatura**, para decidir
se pode ser auto-aprovado (score < {int(m['limiar_risco'] * 100)}% e valor < 1000 €) ou se é retido para o auditor.
O modelo **nunca bloqueia** pedidos: apenas encaminha para decisão humana.

## Dados
- Fonte: `{m['dados']['ficheiro']}` (sintético, sem dados pessoais) — {m['dados']['total']} pedidos, {m['dados']['fraudes']} fraudes.
- Divisão {m['dados']['divisao']}.
- Treino: {m['dados']['treino']['pedidos']} pedidos ({m['dados']['treino']['fraudes']} fraudes) — teste: {m['dados']['teste']['pedidos']} pedidos ({m['dados']['teste']['fraudes']} fraudes).

## Features (calculáveis no momento da submissão)
| Feature | Descrição |
|---|---|
{linhas_feat}

## Seleção do algoritmo (validação cruzada 5 folds no treino, limiar 30%)
| Modelo | F1 | PR-AUC | ROC-AUC | Falsos positivos | Recall |
|---|---|---|---|---|---|
{linhas_cv}

Escolhido: **{m['algoritmo']}** (maior F1 ao limiar de 30% entre os que cumprem falsos positivos < 15%).

## Resultados no conjunto de teste (limiar 30%)
| Métrica | Modelo {m['versao_modelo']} | Heurística v0.1 |
|---|---|---|
| Taxa de falsos positivos (FPR) | **{pct(t['taxa_falsos_positivos_FPR'])}** | {pct(h['taxa_falsos_positivos_FPR'])} |
| Falsos alertas na fila do auditor (FDR) | {pct(t['falsos_alertas_na_fila_FDR'])} | {pct(h['falsos_alertas_na_fila_FDR'])} |
| Recall (fraudes detetadas) | {pct(t['recall_detecao_fraude'])} | {pct(h['recall_detecao_fraude'])} |
| Precisão | {pct(t['precisao'])} | {pct(h['precisao'])} |
| F1 | {t['f1']:.3f} | {h['f1']:.3f} |
| ROC-AUC | {t['roc_auc']:.3f} | {h['roc_auc']:.3f} |
| PR-AUC | {t['pr_auc']:.3f} | {h['pr_auc']:.3f} |
| Taxa de auto-aprovação (STP) | {pct(m['teste_taxa_stp'])} | {pct(m['baseline_heuristica_v01_taxa_stp'])} |

Matriz de confusão (teste): VN={mc['VN']} · FP={mc['FP']} · FN={mc['FN']} · VP={mc['VP']}.

Meta do Plano do SI (falsos positivos < 15%): **{'cumprida' if m['cumpre_meta_falsos_positivos'] else 'NÃO cumprida'}**.

## Deteção por posição na cadeia de fracionamento (teste)
| Posição | Fraudes | Detetadas |
|---|---|---|
{linhas_pos}

O 1.º pedido de uma cadeia é, por natureza, pouco distinguível de um pedido normal (ainda não existe
histórico no NIF); a deteção concentra-se a partir do 2.º pedido, que é quando o fracionamento se materializa.

## Sensibilidade ao limiar (teste)
| Limiar | Falsos positivos | Recall | Precisão | STP |
|---|---|---|---|---|
{linhas_sens}

## Importância global das features
| Feature | Importância |
|---|---|
{linhas_imp}

## Limitações
- Treinado com dados sintéticos com um único tipo de anomalia (fracionamento); não deteta sobrefaturação
  nem fornecedores fictícios sem novo treino.
- O desempenho real só pode ser confirmado com dados históricos da organização e decisões de auditoria.
- Explicabilidade local por oclusão (aproximação); não é uma explicação causal.
"""


if __name__ == "__main__":
    sys.exit(main())
