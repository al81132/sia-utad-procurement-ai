import json
from datetime import datetime, timedelta
from sqlalchemy.orm import Session
from .database import PedidoCompra

LIMITE_AUTO_APROVACAO = 1000.0
LIMIAR_RISCO_IA = 30.0

def calcular_contexto_historico(db: Session, fornecedor_nif: str, valor_atual: float):
    limite_tempo = datetime.utcnow() - timedelta(hours=48)
    pedidos_recentes = (
        db.query(PedidoCompra)
        .filter(
            PedidoCompra.fornecedor_nif == fornecedor_nif,
            PedidoCompra.data_submissao >= limite_tempo
        )
        .all()
    )
    count = len(pedidos_recentes)
    total_acumulado = sum(p.valor for p in pedidos_recentes) + valor_atual
    return count, round(total_acumulado, 2)

def avaliar_pedido(db: Session, pedido: PedidoCompra, simular_falha_ia: bool = False):
    # 1. Cálculos determinísticos do sistema (R5)
    count_48h, total_48h = calcular_contexto_historico(db, pedido.fornecedor_nif, pedido.valor)
    pedido.pedidos_mesmo_nif_48h = count_48h
    pedido.total_acumulado_nif_48h = total_48h
    pedido.violacao_regra_teto = 1 if pedido.valor >= LIMITE_AUTO_APROVACAO else 0

    # 2. Componente de IA (Placeholder v0.1 -> será substituído pelo modelo ML no Passo 3)
    if simular_falha_ia:
        # RNF04: Modo defensivo (Fallback)
        pedido.risk_score = None
        pedido.modo_ia = "FALLBACK"
        pedido.explicabilidade_json = json.dumps(["Serviço de IA indisponível - encaminhamento preventivo"], ensure_ascii=False)
        pedido.estado = "RETIDO_AUDITORIA"
        pedido.motivo_retencao = "Fallback defensivo (RNF04): IA indisponível"
        return pedido

    # Heurística temporária v0.1 para testar o fluxo ponta-a-ponta
    razoes = []
    score = 10.0

    if count_48h >= 1:
        score += 45.0 * count_48h
        razoes.append(f"Frequência anómala: {count_48h + 1} pedidos ao NIF {pedido.fornecedor_nif} em 48h (+{45*count_48h:.0f}%)")
    if total_48h >= LIMITE_AUTO_APROVACAO and pedido.valor < LIMITE_AUTO_APROVACAO:
        score += 25.0
        razoes.append(f"Suspeita de fracionamento: acumulado 48h de {total_48h:.2f}€ ultrapassa teto de {LIMITE_AUTO_APROVACAO}€ (+25%)")
    if not razoes:
        razoes.append("Padrão transacional dentro da normalidade histórica")

    score = min(score, 99.0)
    pedido.risk_score = round(score, 1)
    pedido.modo_ia = "HEURISTICA_V01"
    pedido.explicabilidade_json = json.dumps(razoes, ensure_ascii=False)

    # 3. Gateway de Decisão TO-BE (Straight-Through Processing vs Exceção)
    if pedido.risk_score < LIMIAR_RISCO_IA and pedido.violacao_regra_teto == 0:
        pedido.estado = "APROVADO_AUTO"
        pedido.motivo_retencao = None
    else:
        pedido.estado = "RETIDO_AUDITORIA"
        motivos = []
        if pedido.violacao_regra_teto == 1:
            motivos.append(f"Valor >= {LIMITE_AUTO_APROVACAO}€")
        if pedido.risk_score >= LIMIAR_RISCO_IA:
            motivos.append(f"Score IA ({pedido.risk_score}%) >= {LIMIAR_RISCO_IA}%")
        pedido.motivo_retencao = " | ".join(motivos)

    return pedido