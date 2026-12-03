"""
Medição de latência da triagem (RNF01: < 500 ms por pedido) e execução dos cenários de demonstração.
Usa uma base de dados em memória. Executar a partir da raiz do repositório:

    python -m tests.benchmark_latencia

Grava o resultado em ml/models/avaliacao_prototipo.json (evidência para o relatório de testes).
"""
import json
import platform
import random
import statistics
import time
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app import main as api
from backend.app.database import Base

RAIZ = Path(__file__).resolve().parents[1]
N_PEDIDOS = 200


def cliente():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(bind=engine)
    Sessao = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    def get_db():
        db = Sessao()
        try:
            yield db
        finally:
            db.close()

    api.app.dependency_overrides[api.get_db] = get_db
    return TestClient(api.app)


def main():
    random.seed(7)
    resultado = {"ambiente": {"python": platform.python_version(), "sistema": platform.platform()}}

    with cliente() as c:
        demo = json.loads((RAIZ / "data" / "demo" / "pedidos_demo.json").read_text(encoding="utf-8"))
        cenarios = []
        for i, p in enumerate(demo, start=1):
            d = c.post("/pedidos", json=p).json()
            cenarios.append({
                "cenario": i, "valor": d["valor"], "estado": d["estado"], "risk_score": d["risk_score"],
                "modo_ia": d["modo_ia"], "motivo_retencao": d["motivo_retencao"],
                "razoes": json.loads(d["explicabilidade_json"]),
            })
        resultado["cenarios_demo"] = cenarios
        resultado["modo_ia"] = c.get("/ia/estado").json()["modo"]

    with cliente() as c:
        categorias = ["Material Escritório", "Software/Licenças", "Hardware TI", "Consultoria", "Manutenção", "Logística"]
        nifs = [f"50{random.randint(1000000, 9999999)}" for _ in range(25)]
        tempos = []
        for _ in range(N_PEDIDOS):
            corpo = {
                "requerente_id": f"EMP_{random.randint(1, 30):03d}",
                "fornecedor_nif": random.choice(nifs),
                "categoria": random.choice(categorias),
                "centro_custo": "CC_OPS",
                "valor": round(random.uniform(25, 1500), 2),
            }
            t0 = time.perf_counter()
            c.post("/pedidos", json=corpo)
            tempos.append((time.perf_counter() - t0) * 1000)
        tempos.sort()
        resultado["latencia_ms"] = {
            "pedidos": N_PEDIDOS,
            "media": round(statistics.mean(tempos), 1),
            "mediana": round(statistics.median(tempos), 1),
            "p95": round(tempos[int(0.95 * len(tempos)) - 1], 1),
            "maximo": round(max(tempos), 1),
            "cumpre_rnf01_500ms": max(tempos) < 500,
        }
        resultado["kpis_simulacao"] = c.get("/metricas/kpis").json()

    api.app.dependency_overrides.clear()
    destino = RAIZ / "ml" / "models" / "avaliacao_prototipo.json"
    destino.write_text(json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(resultado["latencia_ms"], indent=2))
    print(f"Resultados gravados em {destino.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
