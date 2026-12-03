"""
Engenharia de features partilhada entre o treino (ml/train_model.py) e a inferência
(backend/app/triage_engine.py).

Princípio: só se usam variáveis que o sistema consegue calcular NO MOMENTO da submissão
de um pedido (a partir do próprio pedido e do histórico das últimas 48h). Assim evita-se
o "training/serving skew" (o modelo ver em produção features calculadas de forma
diferente das do treino).

Nota sobre o dataset sintético: as colunas pré-calculadas do CSV
(pedidos_mesmo_nif_48h, total_acumulado_nif_48h, desvio_media_categoria) NÃO são usadas,
porque foram geradas de forma a separar perfeitamente as classes (todos os pedidos normais
têm 0 pedidos anteriores e desvio <= 1.3; todas as fraudes >= 1 e >= 1.41) e não
correspondem ao que o backend consegue calcular. Usá-las daria métricas artificiais de 100%.
Em vez disso, as janelas de 48h são recalculadas a partir dos dados brutos.
"""
from __future__ import annotations

from datetime import timedelta
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd

TETO_AUTO_APROVACAO = 1000.0       # regra de negócio (RF03 / matriz de riscos)
ZONA_PRE_TETO_MIN = 0.6            # 600 € <= valor < 1000 €: zona típica de fracionamento
JANELA_HORAS = 48

FEATURES: List[str] = [
    "valor",
    "pedidos_mesmo_nif_48h",          # pedidos ANTERIORES ao mesmo NIF nas últimas 48h
    "total_acumulado_nif_48h",        # soma dos anteriores + pedido atual
    "pedidos_mesmo_req_nif_48h",      # pedidos anteriores do mesmo requerente ao mesmo NIF em 48h
    "racio_valor_mediana_categoria",  # valor / mediana histórica da categoria
    "zona_pre_teto",                  # 1 se 600 € <= valor < 1000 €
    "acumulado_excede_teto",          # 1 se acumulado 48h >= 1000 € com pedido individual < 1000 €
]

# Descrição legível de cada feature (usada na AI Governance Sheet e no Model Card)
DESCRICAO_FEATURES: Dict[str, str] = {
    "valor": "Montante do pedido (€)",
    "pedidos_mesmo_nif_48h": "N.º de pedidos anteriores ao mesmo fornecedor (NIF) nas últimas 48h",
    "total_acumulado_nif_48h": "Montante acumulado ao mesmo NIF em 48h, incluindo o pedido atual (€)",
    "pedidos_mesmo_req_nif_48h": "N.º de pedidos anteriores do mesmo requerente ao mesmo NIF em 48h",
    "racio_valor_mediana_categoria": "Valor do pedido / mediana histórica da categoria",
    "zona_pre_teto": "Valor entre 600 € e 999,99 € (logo abaixo do teto de auto-aprovação)",
    "acumulado_excede_teto": "Acumulado 48h >= 1000 € apesar de cada pedido ser < 1000 €",
}


def construir_features(
    valor: float,
    categoria: str,
    pedidos_mesmo_nif_48h: int,
    total_acumulado_nif_48h: float,
    pedidos_mesmo_req_nif_48h: int,
    medianas_categoria: Dict[str, float],
) -> Dict[str, float]:
    """Constrói o vetor de features de UM pedido (usado na inferência)."""
    mediana = medianas_categoria.get(categoria) or medianas_categoria.get("__global__") or 1.0
    return {
        "valor": float(valor),
        "pedidos_mesmo_nif_48h": int(pedidos_mesmo_nif_48h),
        "total_acumulado_nif_48h": float(total_acumulado_nif_48h),
        "pedidos_mesmo_req_nif_48h": int(pedidos_mesmo_req_nif_48h),
        "racio_valor_mediana_categoria": round(float(valor) / float(mediana), 4),
        "zona_pre_teto": int(ZONA_PRE_TETO_MIN * TETO_AUTO_APROVACAO <= valor < TETO_AUTO_APROVACAO),
        "acumulado_excede_teto": int(
            total_acumulado_nif_48h >= TETO_AUTO_APROVACAO and valor < TETO_AUTO_APROVACAO
        ),
    }


def calcular_medianas_categoria(df: pd.DataFrame) -> Dict[str, float]:
    """Mediana do valor por categoria, calculada só com pedidos normais (referência de 'normalidade')."""
    base = df[df["is_fraude"] == 0] if "is_fraude" in df.columns else df
    medianas = base.groupby("categoria")["valor"].median().round(2).to_dict()
    medianas["__global__"] = round(float(base["valor"].median()), 2)
    return {k: float(v) for k, v in medianas.items()}


def calcular_janelas_48h(df: pd.DataFrame) -> pd.DataFrame:
    """
    Recalcula, para cada pedido do histórico, as contagens/acumulados das 48h ANTERIORES,
    tal como o backend faz em tempo real (só conta pedidos já submetidos antes do atual).
    """
    df = df.copy()
    df["data_hora"] = pd.to_datetime(df["data_hora"])
    df = df.sort_values(["data_hora", "id_pedido"], kind="stable").reset_index(drop=True)
    janela = timedelta(hours=JANELA_HORAS)

    cont_nif = np.zeros(len(df), dtype=int)
    total_nif = np.zeros(len(df), dtype=float)
    cont_req_nif = np.zeros(len(df), dtype=int)

    for _, grupo in df.groupby("fornecedor_nif", sort=False):
        idx = grupo.index.to_numpy()
        tempos = grupo["data_hora"].to_numpy()
        valores = grupo["valor"].to_numpy()
        reqs = grupo["requerente_id"].to_numpy()
        for pos, i in enumerate(idx):
            inicio = tempos[pos] - np.timedelta64(int(janela.total_seconds()), "s")
            anteriores = [k for k in range(pos) if tempos[k] >= inicio]
            cont_nif[i] = len(anteriores)
            total_nif[i] = round(float(valores[anteriores].sum()) + float(valores[pos]), 2)
            cont_req_nif[i] = sum(1 for k in anteriores if reqs[k] == reqs[pos])

    df["pedidos_mesmo_nif_48h"] = cont_nif
    df["total_acumulado_nif_48h"] = total_nif
    df["pedidos_mesmo_req_nif_48h"] = cont_req_nif
    return df


def matriz_features(df: pd.DataFrame, medianas_categoria: Dict[str, float]) -> pd.DataFrame:
    """Aplica construir_features a um DataFrame com as janelas já calculadas."""
    linhas: Iterable[Dict[str, float]] = (
        construir_features(
            valor=r.valor,
            categoria=r.categoria,
            pedidos_mesmo_nif_48h=r.pedidos_mesmo_nif_48h,
            total_acumulado_nif_48h=r.total_acumulado_nif_48h,
            pedidos_mesmo_req_nif_48h=r.pedidos_mesmo_req_nif_48h,
            medianas_categoria=medianas_categoria,
        )
        for r in df.itertuples(index=False)
    )
    return pd.DataFrame(list(linhas), columns=FEATURES)
