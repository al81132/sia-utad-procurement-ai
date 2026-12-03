from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text
from sqlalchemy.orm import declarative_base, sessionmaker

DATABASE_URL = "sqlite:///./procurement_sia.db"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class PedidoCompra(Base):
    __tablename__ = "pedidos_compra"

    id = Column(Integer, primary_key=True, index=True)
    requerente_id = Column(String, index=True)
    fornecedor_nif = Column(String, index=True)
    categoria = Column(String)
    centro_custo = Column(String)
    valor = Column(Float)
    descricao = Column(String, nullable=True)
    data_submissao = Column(DateTime, default=datetime.utcnow)

    # Dados calculados pelo sistema (Regras determinísticas - R5)
    pedidos_mesmo_nif_48h = Column(Integer, default=0)
    total_acumulado_nif_48h = Column(Float, default=0.0)
    violacao_regra_teto = Column(Integer, default=0)  # 1 se valor >= 1000€

    # Resultados produzidos pela IA (R5)
    risk_score = Column(Float, nullable=True)
    explicabilidade_json = Column(Text, nullable=True)
    modo_ia = Column(String, default="HEURISTICA_V01")

    # Estado e Decisão (Human-in-the-Loop)
    estado = Column(String, default="PENDENTE")
    motivo_retencao = Column(String, nullable=True)
    auditor_id = Column(String, nullable=True)
    justificacao_auditor = Column(String, nullable=True)
    data_decisao = Column(DateTime, nullable=True)

def init_db():
    Base.metadata.create_all(bind=engine)