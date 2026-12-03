# SIA Procurement AI — Apoio à Decisão na Validação de Compras

Protótipo do trabalho prático de **Sistemas de Informação Avançados** (Mestrado em Engenharia Informática, UTAD 2026/2027).

O sistema faz a **triagem preditiva de pedidos de compra** segundo o princípio de **Gestão por Exceção**:

- pedidos rotineiros e de baixo risco (score < 30% **e** valor < 1000 €) são **auto-aprovados** (Straight-Through Processing);
- os restantes são **retidos** na fila do auditor, com o score de risco e os fatores explicativos (XAI);
- o auditor toma sempre a decisão final (**Aprovar**, **Pedir esclarecimento** ou **Bloquear**). O sistema nunca bloqueia sozinho.

Fluxo completo: `dados (ERP simulado) → análise (regras + modelo ML) → recomendação (score + XAI) → decisão humana`.

## Estrutura

```
backend/            API FastAPI (motor de triagem, decisões, KPIs)
  app/main.py         endpoints REST
  app/triage_engine.py  regras + modelo ML + modo FALLBACK
  app/database.py     modelo de dados (SQLite)
frontend/app.py     dashboard Streamlit (fila de exceções, simulador ERP, histórico)
ml/                 componente de Machine Learning
  features.py         features calculáveis no momento da submissão
  train_model.py      treino, avaliação e exportação do modelo
  inference.py        inferência e explicabilidade (XAI por oclusão)
  models/             modelo_risco.joblib, metricas.json, MODEL_CARD.md
data/
  generate_dataset.py dados sintéticos (Faker)
  raw/compras_historicas.csv  histórico de 1999 pedidos (249 fraudes)
  demo/pedidos_demo.json      4 cenários de demonstração
tests/              testes funcionais e de segurança (pytest)
```

## Instalação (Windows / PowerShell)

Requer Python 3.11 ou superior.

```powershell
git clone https://github.com/<organizacao>/sia-utad-procurement-ai.git
cd sia-utad-procurement-ai
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
```

Em Linux/macOS, ativar com `source .venv/bin/activate`.

## Treinar o modelo

O repositório já inclui o modelo treinado em `ml/models/`. Para o voltar a treinar (por exemplo, depois de regenerar os dados ou mudar a versão do scikit-learn):

```powershell
python -m ml.train_model
```

O script compara 3 algoritmos (Random Forest, Histogram Gradient Boosting, Regressão Logística) com validação cruzada, escolhe o melhor e exporta:

- `ml/models/modelo_risco.joblib`: modelo e metadados;
- `ml/models/metricas.json`: métricas de avaliação;
- `ml/models/MODEL_CARD.md`: ficha do modelo.

O script termina com erro (código 1) se o modelo não cumprir a meta de **falsos positivos < 15%**.

## Executar

Todos os comandos correm a partir da raiz do repositório, com o `.venv` ativo.

**Terminal 1: API**
```powershell
uvicorn backend.app.main:app --reload
```
Documentação da API: http://127.0.0.1:8000/docs

**Terminal 2: dashboard**
```powershell
streamlit run frontend/app.py
```
Dashboard: http://localhost:8501

## Demonstração

1. No separador **Submeter Pedido (Simulador ERP)**, carregar em **Executar Lote de Demonstração (4 Pedidos)**:
   - Pedido 1 (145,50 €, rotina): auto-aprovado;
   - Pedido 2 (2400 €): retido pela regra do teto;
   - Pedido 3 (890 €, EMP_019): auto-aprovado, porque ainda não há padrão;
   - Pedido 4 (920 €, mesmo requerente e NIF): retido pela IA por **fracionamento**, com score de cerca de 82%.
2. No separador **Fila de Exceções**, ver as três colunas: dados observados (ERP), cálculos do sistema e resultado da IA. Decidir com uma justificação.
3. Ativar **Simular Falha do Serviço de IA** na barra lateral e submeter um pedido rotineiro: fica retido em modo `FALLBACK` (RNF04).
4. O separador **Histórico** mostra o registo de todas as decisões, automáticas e humanas.

Para recomeçar a demonstração do zero, parar a API e apagar `procurement_sia.db`.

## Testes

```powershell
python -m pytest
```

São 23 testes, funcionais (TF) e de segurança/validação (TS). Usam uma base de dados em memória e não alteram `procurement_sia.db`.

## Componente de IA (resumo)

| | |
|---|---|
| Finalidade | Prever a probabilidade de um pedido ser fracionamento de fatura |
| Algoritmo | Escolhido por validação cruzada (ver `ml/models/MODEL_CARD.md`) |
| Avaliação | Divisão temporal 80/20; métricas em `ml/models/metricas.json` |
| Explicabilidade | Contribuição de cada fator em pontos percentuais (oclusão), mostrada ao auditor |
| Supervisão humana | O auditor decide todos os pedidos retidos; o sistema nunca bloqueia |
| Falha do modelo | Modo `FALLBACK`: sem auto-aprovação, tudo para revisão manual |

## Equipa

João Fonseca (al81048) · Rafael Júlio (al81132) · Francisco Pinto (al82040) · Vítor Coutinho (al79343)
