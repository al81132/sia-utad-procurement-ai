"""Fixtures: API com base de dados SQLite temporária (não toca em procurement_sia.db)."""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from backend.app import main as api  # noqa: E402
from backend.app import triage_engine  # noqa: E402
from backend.app.database import Base  # noqa: E402


@pytest.fixture()
def client():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(bind=engine)
    Sessao = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    def get_db_teste():
        db = Sessao()
        try:
            yield db
        finally:
            db.close()

    api.app.dependency_overrides[api.get_db] = get_db_teste
    triage_engine.obter_modelo(recarregar=True)
    with TestClient(api.app) as c:
        yield c
    api.app.dependency_overrides.clear()
    triage_engine.obter_modelo(recarregar=True)


def pedido(**extra):
    base = {
        "requerente_id": "EMP_004",
        "fornecedor_nif": "502867825",
        "categoria": "Material Escritório",
        "centro_custo": "CC_FIN",
        "valor": 145.50,
        "descricao": "Compra rotineira",
    }
    base.update(extra)
    return base
