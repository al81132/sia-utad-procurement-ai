from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field

class PedidoCreate(BaseModel):
    requerente_id: str = Field(..., example="EMP_019")
    fornecedor_nif: str = Field(..., example="501234567")
    categoria: str = Field(..., example="Consultoria")
    centro_custo: str = Field(..., example="CC_OPS")
    valor: float = Field(..., gt=0, example=890.0)
    descricao: Optional[str] = None

class DecisaoAuditor(BaseModel):
    auditor_id: str = Field(..., example="AUD_MARTA")
    decisao: str = Field(..., pattern="^(APROVADO_HUMANO|BLOQUEADO|ESCLARECIMENTO)$")
    justificacao: str = Field(..., min_length=3)

class PedidoResponse(BaseModel):
    id: int
    requerente_id: str
    fornecedor_nif: str
    categoria: str
    centro_custo: str
    valor: float
    descricao: Optional[str]
    data_submissao: datetime
    pedidos_mesmo_nif_48h: int
    total_acumulado_nif_48h: float
    violacao_regra_teto: int
    risk_score: Optional[float]
    explicabilidade_json: Optional[str]
    modo_ia: str
    estado: str
    motivo_retencao: Optional[str]
    auditor_id: Optional[str]
    justificacao_auditor: Optional[str]
    data_decisao: Optional[datetime]

    class Config:
        from_attributes = True