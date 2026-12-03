# Model Card — LOGREG_V1.0

Gerado automaticamente por `python -m ml.train_model` em 2026-12-03T18:50:42+00:00 (scikit-learn 1.9.1).

## Finalidade
Estimar a probabilidade (0–100%) de um pedido de compra ser **fracionamento de fatura**, para decidir
se pode ser auto-aprovado (score < 30% e valor < 1000 €) ou se é retido para o auditor.
O modelo **nunca bloqueia** pedidos: apenas encaminha para decisão humana.

## Dados
- Fonte: `data/raw/compras_historicas.csv` (sintético, sem dados pessoais) — 1999 pedidos, 249 fraudes.
- Divisão temporal 80/20 (treino = mais antigo, teste = mais recente).
- Treino: 1599 pedidos (197 fraudes) — teste: 400 pedidos (52 fraudes).

## Features (calculáveis no momento da submissão)
| Feature | Descrição |
|---|---|
| `valor` | Montante do pedido (€) |
| `pedidos_mesmo_nif_48h` | N.º de pedidos anteriores ao mesmo fornecedor (NIF) nas últimas 48h |
| `total_acumulado_nif_48h` | Montante acumulado ao mesmo NIF em 48h, incluindo o pedido atual (€) |
| `pedidos_mesmo_req_nif_48h` | N.º de pedidos anteriores do mesmo requerente ao mesmo NIF em 48h |
| `racio_valor_mediana_categoria` | Valor do pedido / mediana histórica da categoria |
| `zona_pre_teto` | Valor entre 600 € e 999,99 € (logo abaixo do teto de auto-aprovação) |
| `acumulado_excede_teto` | Acumulado 48h >= 1000 € apesar de cada pedido ser < 1000 € |

## Seleção do algoritmo (validação cruzada 5 folds no treino, limiar 30%)
| Modelo | F1 | PR-AUC | ROC-AUC | Falsos positivos | Recall |
|---|---|---|---|---|---|
| RandomForest | 0.747 | 0.817 | 0.955 | 2.6% | 70.6% |
| HistGradientBoosting | 0.733 | 0.819 | 0.956 | 3.2% | 71.1% |
| LogisticRegression | 0.765 | 0.790 | 0.946 | 1.1% | 67.0% |

Escolhido: **LogisticRegression** (maior F1 ao limiar de 30% entre os que cumprem falsos positivos < 15%).

## Resultados no conjunto de teste (limiar 30%)
| Métrica | Modelo LOGREG_V1.0 | Heurística v0.1 |
|---|---|---|
| Taxa de falsos positivos (FPR) | **0.6%** | 56.9% |
| Falsos alertas na fila do auditor (FDR) | 5.1% | 80.8% |
| Recall (fraudes detetadas) | 71.2% | 90.4% |
| Precisão | 94.9% | 19.2% |
| F1 | 0.813 | 0.317 |
| ROC-AUC | 0.959 | 0.779 |
| PR-AUC | 0.862 | 0.285 |
| Taxa de auto-aprovação (STP) | 80.8% | 35.0% |

Matriz de confusão (teste): VN=346 · FP=2 · FN=15 · VP=37.

Meta do Plano do SI (falsos positivos < 15%): **cumprida**.

## Deteção por posição na cadeia de fracionamento (teste)
| Posição | Fraudes | Detetadas |
|---|---|---|
| 1.º pedido da cadeia | 15 | 0.0% |
| 2.º pedido | 17 | 100.0% |
| 3.º pedido ou seguinte | 20 | 100.0% |

O 1.º pedido de uma cadeia é, por natureza, pouco distinguível de um pedido normal (ainda não existe
histórico no NIF); a deteção concentra-se a partir do 2.º pedido, que é quando o fracionamento se materializa.

## Sensibilidade ao limiar (teste)
| Limiar | Falsos positivos | Recall | Precisão | STP |
|---|---|---|---|---|
| 20% | 2.0% | 71.2% | 84.1% | 79.5% |
| 30% | 0.6% | 71.2% | 94.9% | 80.8% |
| 40% | 0.6% | 71.2% | 94.9% | 80.8% |
| 50% | 0.6% | 71.2% | 94.9% | 80.8% |
| 60% | 0.6% | 71.2% | 94.9% | 80.8% |
| 70% | 0.6% | 69.2% | 94.7% | 81.0% |

## Importância global das features
| Feature | Importância |
|---|---|
| `zona_pre_teto` | 0.514 |
| `pedidos_mesmo_req_nif_48h` | 0.263 |
| `total_acumulado_nif_48h` | 0.060 |
| `racio_valor_mediana_categoria` | 0.054 |
| `valor` | 0.047 |
| `pedidos_mesmo_nif_48h` | 0.033 |
| `acumulado_excede_teto` | 0.028 |

## Limitações
- Treinado com dados sintéticos com um único tipo de anomalia (fracionamento); não deteta sobrefaturação
  nem fornecedores fictícios sem novo treino.
- O desempenho real só pode ser confirmado com dados históricos da organização e decisões de auditoria.
- Explicabilidade local por oclusão (aproximação); não é uma explicação causal.
