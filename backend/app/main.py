import time
from datetime import datetime
from typing import List
from fastapi import FastAPI, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from .database import SessionLocal, PedidoCompra, init_db
from .schemas import PedidoCreate, PedidoResponse, DecisaoAuditor
from .triage_engine import avaliar_pedido, estado_ia, obter_modelo

app = FastAPI(
    title="SIA Procurement AI - Apoio à Decisão por Exceção",
    description="API de triagem preditiva de compras com Human-in-the-Loop (UTAD MEI 2026/2027)",
    version="1.0.0"
)

@app.on_event("startup")
def on_startup():
    init_db()
    obter_modelo()  # carrega o modelo de ML (ou ativa o modo FALLBACK se não existir)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

@app.post("/pedidos", response_model=PedidoResponse)
def submeter_pedido(
    dados: PedidoCreate,
    simular_falha_ia: bool = Query(False, description="Testar RNF04 (Fallback defensivo)"),
    db: Session = Depends(get_db)
):
    inicio = time.perf_counter()
    novo_pedido = PedidoCompra(**dados.model_dump())
    novo_pedido = avaliar_pedido(db, novo_pedido, simular_falha_ia=simular_falha_ia)

    db.add(novo_pedido)
    db.commit()
    db.refresh(novo_pedido)

    latencia_ms = (time.perf_counter() - inicio) * 1000
    print(f"[TRIAGEM] Pedido #{novo_pedido.id} | Estado: {novo_pedido.estado} | Score: {novo_pedido.risk_score} | Latência: {latencia_ms:.2f}ms")
    return novo_pedido

@app.get("/pedidos", response_model=List[PedidoResponse])
def listar_todos_pedidos(db: Session = Depends(get_db)):
    return db.query(PedidoCompra).order_by(PedidoCompra.id.desc()).all()

@app.get("/pedidos/excecoes", response_model=List[PedidoResponse])
def listar_fila_auditor(db: Session = Depends(get_db)):
    return (
        db.query(PedidoCompra)
        .filter(PedidoCompra.estado == "RETIDO_AUDITORIA")
        .order_by(PedidoCompra.risk_score.desc().nullsfirst())
        .all()
    )

@app.post("/pedidos/{pedido_id}/decisao", response_model=PedidoResponse)
def registar_decisao_auditor(pedido_id: int, decisao: DecisaoAuditor, db: Session = Depends(get_db)):
    pedido = db.query(PedidoCompra).filter(PedidoCompra.id == pedido_id).first()
    if not pedido:
        raise HTTPException(status_code=404, detail="Pedido não encontrado")
    if pedido.estado != "RETIDO_AUDITORIA":
        raise HTTPException(status_code=400, detail=f"Pedido não está pendente de auditoria (Estado atual: {pedido.estado})")

    pedido.estado = decisao.decisao
    pedido.auditor_id = decisao.auditor_id
    pedido.justificacao_auditor = decisao.justificacao
    pedido.data_decisao = datetime.utcnow()

    db.commit()
    db.refresh(pedido)
    return pedido

@app.get("/ia/estado")
def obter_estado_ia():
    """Modo da componente de IA (modelo ML ou FALLBACK), versão e métricas de avaliação."""
    return estado_ia()

@app.get("/metricas/kpis")
def obter_kpis(db: Session = Depends(get_db)):
    total = db.query(PedidoCompra).count()
    auto_aprovados = db.query(PedidoCompra).filter(PedidoCompra.estado == "APROVADO_AUTO").count()
    retidos = db.query(PedidoCompra).filter(PedidoCompra.estado == "RETIDO_AUDITORIA").count()
    bloqueados = db.query(PedidoCompra).filter(PedidoCompra.estado == "BLOQUEADO").count()
    aprovados_humano = db.query(PedidoCompra).filter(PedidoCompra.estado == "APROVADO_HUMANO").count()
    esclarecimento = db.query(PedidoCompra).filter(PedidoCompra.estado == "ESCLARECIMENTO").count()

    taxa_stp = round((auto_aprovados / total * 100), 1) if total > 0 else 0.0
    return {
        "total_pedidos": total,
        "auto_aprovados_stp": auto_aprovados,
        "taxa_automacao_percent": taxa_stp,
        "pendentes_auditoria": retidos,
        "bloqueados_auditor": bloqueados,
        "aprovados_auditor": aprovados_humano,
        "em_esclarecimento": esclarecimento
    }