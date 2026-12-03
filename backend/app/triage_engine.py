"""
Motor de triagem TO-BE (Gestão por Exceção).

Fluxo para cada pedido submetido:
 1. Cálculos determinísticos do sistema (R5 — "resultados calculados pelo sistema"):
    contexto das últimas 48h ao mesmo NIF e regra do teto de 1000 €.
 2. Componente de IA (R5 — "resultados produzidos por IA"):
    modelo de ML treinado por `python -m ml.train_model` (ml/models/modelo_risco.joblib),
    que devolve o risk_score (0-100%) e os fatores explicativos (XAI).
 3. Gateway de decisão: auto-aprovação (STP) só se score < 30% E valor < 1000 €;
    caso contrário o pedido é retido para o auditor (Human-in-the-Loop).

Modo FALLBACK (RNF04): se o ficheiro do modelo não existir, não carregar, ou a inferência
falhar, o sistema NÃO auto-aprova nada — todos os pedidos são retidos para revisão manual.
"""
import json
import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

from sqlalchemy.orm import Session

from .database import PedidoCompra

# Garante que o pacote `ml/` (na raiz do repositório) é importável, seja qual for a pasta
# a partir da qual o uvicorn é lançado.
RAIZ_REPO = Path(__file__).resolve().parents[2]
if str(RAIZ_REPO) not in sys.path:
    sys.path.insert(0, str(RAIZ_REPO))

from ml.features import construir_features  # noqa: E402
from ml.inference import CAMINHO_MODELO, ModeloRisco, explicar  # noqa: E402

log = logging.getLogger("triagem")

LIMITE_AUTO_APROVACAO = 1000.0
LIMIAR_RISCO_IA = 30.0
JANELA_HORAS = 48

_modelo: Optional[ModeloRisco] = None
_erro_modelo: Optional[str] = None


def obter_modelo(recarregar: bool = False) -> Optional[ModeloRisco]:
    """Carrega o modelo uma vez (cache). Devolve None se não existir ou for inválido."""
    global _modelo, _erro_modelo
    if _modelo is not None and not recarregar:
        return _modelo
    try:
        _modelo = ModeloRisco.carregar()
        _erro_modelo = None
        log.info("Modelo de risco carregado: %s", _modelo.versao)
    except Exception as exc:  # ficheiro em falta, versão incompatível, etc.
        _modelo = None
        _erro_modelo = f"{type(exc).__name__}: {exc}"
        log.warning("Modelo de risco indisponível -> modo FALLBACK (%s)", _erro_modelo)
    return _modelo


def estado_ia() -> dict:
    """Informação sobre a componente de IA (para a API e para o dashboard)."""
    modelo = obter_modelo()
    if modelo is None:
        return {
            "modo": "FALLBACK",
            "modelo_carregado": False,
            "caminho_modelo": str(CAMINHO_MODELO.relative_to(RAIZ_REPO)).replace("\\", "/"),
            "erro": _erro_modelo,
            "limiar_risco": LIMIAR_RISCO_IA,
        }
    return {
        "modo": f"ML_{modelo.versao}",
        "modelo_carregado": True,
        "versao_modelo": modelo.versao,
        "limiar_risco": LIMIAR_RISCO_IA,
        "metricas_teste": modelo.metricas_resumo,
    }


def calcular_contexto_historico(db: Session, fornecedor_nif: str, requerente_id: str, valor_atual: float):
    """Pedidos ANTERIORES ao mesmo NIF nas últimas 48h (tal como no treino do modelo)."""
    limite_tempo = datetime.utcnow() - timedelta(hours=JANELA_HORAS)
    pedidos_recentes = (
        db.query(PedidoCompra)
        .filter(
            PedidoCompra.fornecedor_nif == fornecedor_nif,
            PedidoCompra.data_submissao >= limite_tempo,
        )
        .all()
    )
    count = len(pedidos_recentes)
    count_mesmo_req = sum(1 for p in pedidos_recentes if p.requerente_id == requerente_id)
    total_acumulado = sum(p.valor for p in pedidos_recentes) + valor_atual
    return count, count_mesmo_req, round(total_acumulado, 2)


def _aplicar_fallback(pedido: PedidoCompra, motivo: str) -> PedidoCompra:
    """RNF04: sem IA não há auto-aprovação; o pedido segue para revisão manual."""
    pedido.risk_score = None
    pedido.modo_ia = "FALLBACK"
    pedido.explicabilidade_json = json.dumps(
        [f"Serviço de IA indisponível ({motivo}) — encaminhamento preventivo para revisão manual"],
        ensure_ascii=False,
    )
    pedido.estado = "RETIDO_AUDITORIA"
    motivos = [f"Fallback defensivo (RNF04): {motivo}"]
    if pedido.violacao_regra_teto == 1:
        motivos.append(f"Valor >= {LIMITE_AUTO_APROVACAO:.0f}€")
    pedido.motivo_retencao = " | ".join(motivos)
    return pedido


def avaliar_pedido(db: Session, pedido: PedidoCompra, simular_falha_ia: bool = False):
    # 1. Cálculos determinísticos do sistema (R5)
    count_48h, count_req_48h, total_48h = calcular_contexto_historico(
        db, pedido.fornecedor_nif, pedido.requerente_id, pedido.valor
    )
    pedido.pedidos_mesmo_nif_48h = count_48h
    pedido.total_acumulado_nif_48h = total_48h
    pedido.violacao_regra_teto = 1 if pedido.valor >= LIMITE_AUTO_APROVACAO else 0

    # 2. Componente de IA (R5) — com modo FALLBACK (RNF04)
    if simular_falha_ia:
        return _aplicar_fallback(pedido, "falha simulada pelo operador")

    modelo = obter_modelo()
    if modelo is None:
        return _aplicar_fallback(pedido, "modelo de ML não encontrado ou inválido")

    try:
        x = construir_features(
            valor=pedido.valor,
            categoria=pedido.categoria,
            pedidos_mesmo_nif_48h=count_48h,
            total_acumulado_nif_48h=total_48h,
            pedidos_mesmo_req_nif_48h=count_req_48h,
            medianas_categoria=modelo.medianas_categoria,
        )
        resultado = modelo.prever(x)
        razoes = explicar(
            resultado, x,
            contexto={
                "fornecedor_nif": pedido.fornecedor_nif,
                "requerente_id": pedido.requerente_id,
                "categoria": pedido.categoria,
            },
        )
    except Exception as exc:
        log.exception("Falha na inferência do modelo")
        return _aplicar_fallback(pedido, f"erro na inferência: {type(exc).__name__}")

    pedido.risk_score = resultado.risk_score
    pedido.modo_ia = f"ML_{resultado.versao_modelo}"
    pedido.explicabilidade_json = json.dumps(razoes, ensure_ascii=False)

    # 3. Gateway de Decisão TO-BE (Straight-Through Processing vs Exceção)
    if pedido.risk_score < LIMIAR_RISCO_IA and pedido.violacao_regra_teto == 0:
        pedido.estado = "APROVADO_AUTO"
        pedido.motivo_retencao = None
    else:
        pedido.estado = "RETIDO_AUDITORIA"
        motivos = []
        if pedido.violacao_regra_teto == 1:
            motivos.append(f"Valor >= {LIMITE_AUTO_APROVACAO:.0f}€")
        if pedido.risk_score >= LIMIAR_RISCO_IA:
            motivos.append(f"Score IA ({pedido.risk_score}%) >= {LIMIAR_RISCO_IA:.0f}%")
        pedido.motivo_retencao = " | ".join(motivos)

    return pedido
