"""
Inferência e explicabilidade (XAI) do modelo de risco.

- `ModeloRisco.carregar()` lê o artefacto exportado por ml/train_model.py.
- `prever()` devolve o risk_score (0-100) e as contribuições de cada feature.

Explicabilidade local por oclusão (model-agnostic):
para cada feature, substitui-se o valor do pedido pelo valor de referência de um pedido
normal (mediana dos pedidos legítimos do treino) e mede-se quanto o score desce/sobe.
A diferença, em pontos percentuais (p.p.), é a contribuição dessa feature para o risco
deste pedido concreto. Com 7 features isto custa 8 inferências (< 50 ms), compatível
com o RNF01 (< 500 ms), e não exige bibliotecas externas como SHAP.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import pandas as pd

from .features import FEATURES, TETO_AUTO_APROVACAO

CAMINHO_MODELO = Path(__file__).resolve().parent / "models" / "modelo_risco.joblib"


@dataclass
class ResultadoInferencia:
    risk_score: float                          # 0-100
    contribuicoes: List[Tuple[str, float]]     # (feature, p.p.), ordenadas por |impacto|
    versao_modelo: str


class ModeloRisco:
    def __init__(self, artefacto: dict):
        self.modelo = artefacto["modelo"]
        self.features: List[str] = artefacto["features"]
        self.referencia: Dict[str, float] = artefacto["referencia"]
        self.medianas_categoria: Dict[str, float] = artefacto["medianas_categoria"]
        self.versao: str = artefacto["versao"]
        self.limiar_risco: float = artefacto["limiar_risco"]
        self.metricas_resumo: dict = artefacto.get("metricas_resumo", {})
        if self.features != FEATURES:
            raise ValueError("O artefacto foi treinado com features diferentes das do código atual")

    @classmethod
    def carregar(cls, caminho: Optional[Path] = None) -> "ModeloRisco":
        caminho = Path(caminho or CAMINHO_MODELO)
        if not caminho.exists():
            raise FileNotFoundError(f"Modelo não encontrado em {caminho}")
        return cls(joblib.load(caminho))

    def _proba(self, linhas: List[Dict[str, float]]) -> List[float]:
        X = pd.DataFrame(linhas, columns=self.features)
        return list(self.modelo.predict_proba(X)[:, 1])

    def prever(self, x: Dict[str, float]) -> ResultadoInferencia:
        variantes = [x] + [{**x, f: self.referencia[f]} for f in self.features]
        probs = self._proba(variantes)
        base = probs[0]
        contribs = [
            (f, round((base - probs[i + 1]) * 100, 1)) for i, f in enumerate(self.features)
        ]
        contribs.sort(key=lambda c: abs(c[1]), reverse=True)
        return ResultadoInferencia(round(base * 100, 1), contribs, self.versao)


def explicar(
    resultado: ResultadoInferencia,
    x: Dict[str, float],
    contexto: Dict[str, str],
    minimo: int = 2,
    limiar_pp: float = 1.0,
) -> List[str]:
    """
    Converte as contribuições em frases para o auditor (RF05: pelo menos 2 fatores).
    Mostra todos os fatores com |impacto| >= limiar_pp e, no mínimo, os `minimo` mais fortes.
    """
    nif = contexto.get("fornecedor_nif", "?")
    req = contexto.get("requerente_id", "?")
    cat = contexto.get("categoria", "?")

    def frase(feature: str) -> str:
        v = x[feature]
        if feature == "pedidos_mesmo_req_nif_48h":
            return f"{req} já submeteu {int(v)} pedido(s) ao NIF {nif} nas últimas 48h"
        if feature == "pedidos_mesmo_nif_48h":
            return f"{int(v)} pedido(s) anterior(es) ao NIF {nif} nas últimas 48h (todos os requerentes)"
        if feature == "total_acumulado_nif_48h":
            return f"Acumulado de {v:.2f} € ao NIF {nif} em 48h (teto individual: {TETO_AUTO_APROVACAO:.0f} €)"
        if feature == "acumulado_excede_teto":
            return ("Acumulado 48h ultrapassa o teto apesar de cada pedido ficar abaixo dele "
                    "(padrão de fracionamento)" if v else "Acumulado 48h abaixo do teto de 1000 €")
        if feature == "zona_pre_teto":
            return ("Valor logo abaixo do teto de aprovação (600–999,99 €)" if v
                    else "Valor fora da zona imediatamente abaixo do teto")
        if feature == "racio_valor_mediana_categoria":
            return f"Valor = {v:.2f}× a mediana histórica da categoria «{cat}»"
        if feature == "valor":
            return f"Montante do pedido: {v:.2f} €"
        return feature

    escolhidas = [c for c in resultado.contribuicoes if abs(c[1]) >= limiar_pp]
    if len(escolhidas) < minimo:
        escolhidas = resultado.contribuicoes[:minimo]

    razoes = []
    for feature, pp in escolhidas:
        if abs(pp) < 0.05:
            razoes.append(f"{frase(feature)} — sem impacto relevante no risco")
            continue
        efeito = "aumenta" if pp > 0 else "reduz"
        razoes.append(f"{frase(feature)} — {efeito} o risco ({pp:+.1f} p.p.)")
    return razoes
