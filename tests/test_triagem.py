"""
Testes funcionais e de segurança do protótipo (Plano de testes — secção 11 do relatório).
Executar a partir da raiz do repositório:  python -m pytest -v
"""
import json
import time
from pathlib import Path

import pytest

from backend.app import triage_engine
from tests.conftest import pedido

RAIZ = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- Funcionais
def test_tf01_pedido_rotineiro_auto_aprovado(client):
    r = client.post("/pedidos", json=pedido())
    assert r.status_code == 200
    d = r.json()
    assert d["estado"] == "APROVADO_AUTO"
    assert d["modo_ia"].startswith("ML_")
    assert d["risk_score"] is not None and d["risk_score"] < 30


def test_tf02_valor_acima_do_teto_retido_mesmo_com_score_baixo(client):
    d = client.post("/pedidos", json=pedido(requerente_id="EMP_012", fornecedor_nif="501419610",
                                             categoria="Software/Licenças", valor=2400.0)).json()
    assert d["estado"] == "RETIDO_AUDITORIA"
    assert d["violacao_regra_teto"] == 1
    assert "1000" in d["motivo_retencao"]


def test_tf03_fracionamento_retido_pela_ia_com_explicacao(client):
    base = dict(requerente_id="EMP_019", fornecedor_nif="505614226", categoria="Consultoria",
                centro_custo="CC_OPS")
    p1 = client.post("/pedidos", json=pedido(valor=890.0, **base)).json()
    p2 = client.post("/pedidos", json=pedido(valor=920.0, **base)).json()
    assert p1["estado"] == "APROVADO_AUTO"           # 1.º pedido: ainda sem padrão
    assert p2["estado"] == "RETIDO_AUDITORIA"        # 2.º pedido: fracionamento
    assert p2["risk_score"] >= 30
    assert p2["pedidos_mesmo_nif_48h"] == 1
    assert p2["total_acumulado_nif_48h"] == pytest.approx(1810.0)
    razoes = json.loads(p2["explicabilidade_json"])
    assert len(razoes) >= 2                          # RF05: >= 2 fatores explicativos
    assert any("EMP_019" in r for r in razoes)


def test_tf04_fila_de_excecoes_ordenada_por_risco(client):
    base = dict(requerente_id="EMP_019", fornecedor_nif="505614226", categoria="Consultoria")
    client.post("/pedidos", json=pedido(valor=890.0, **base))
    client.post("/pedidos", json=pedido(valor=920.0, **base))
    client.post("/pedidos", json=pedido(valor=2400.0, fornecedor_nif="501419610"))
    fila = client.get("/pedidos/excecoes").json()
    assert len(fila) == 2
    assert all(p["estado"] == "RETIDO_AUDITORIA" for p in fila)
    assert fila[0]["risk_score"] >= fila[1]["risk_score"]


@pytest.mark.parametrize("decisao", ["APROVADO_HUMANO", "BLOQUEADO", "ESCLARECIMENTO"])
def test_tf05_decisao_humana_registada(client, decisao):
    pid = client.post("/pedidos", json=pedido(valor=2400.0)).json()["id"]
    r = client.post(f"/pedidos/{pid}/decisao",
                    json={"auditor_id": "AUD_MARTA", "decisao": decisao, "justificacao": "Teste"})
    assert r.status_code == 200
    d = r.json()
    assert d["estado"] == decisao
    assert d["auditor_id"] == "AUD_MARTA"
    assert d["data_decisao"] is not None
    assert all(p["id"] != pid for p in client.get("/pedidos/excecoes").json())


def test_tf06_fallback_simulado_retem_tudo(client):
    d = client.post("/pedidos", params={"simular_falha_ia": True}, json=pedido()).json()
    assert d["modo_ia"] == "FALLBACK"
    assert d["risk_score"] is None
    assert d["estado"] == "RETIDO_AUDITORIA"


def test_tf07_fallback_quando_modelo_nao_existe(client, monkeypatch, tmp_path):
    monkeypatch.setattr("ml.inference.CAMINHO_MODELO", tmp_path / "nao_existe.joblib")
    triage_engine.obter_modelo(recarregar=True)
    assert client.get("/ia/estado").json()["modo"] == "FALLBACK"
    d = client.post("/pedidos", json=pedido()).json()
    assert d["modo_ia"] == "FALLBACK"
    assert d["estado"] == "RETIDO_AUDITORIA"        # sem IA nunca há auto-aprovação


def test_tf08_estado_ia_e_kpis(client):
    ia = client.get("/ia/estado").json()
    assert ia["modelo_carregado"] is True and ia["limiar_risco"] == 30
    client.post("/pedidos", json=pedido())
    client.post("/pedidos", json=pedido(valor=2400.0, fornecedor_nif="501419610"))
    k = client.get("/metricas/kpis").json()
    assert k["total_pedidos"] == 2 and k["auto_aprovados_stp"] == 1
    assert k["taxa_automacao_percent"] == 50.0


def test_tf09_latencia_triagem_abaixo_500ms(client):
    client.post("/pedidos", json=pedido())  # aquecimento
    tempos = []
    for i in range(20):
        t0 = time.perf_counter()
        client.post("/pedidos", json=pedido(fornecedor_nif=f"50{i:07d}"))
        tempos.append((time.perf_counter() - t0) * 1000)
    assert max(tempos) < 500, f"latência máxima {max(tempos):.1f} ms"


def test_tf10_metricas_do_modelo_cumprem_meta_falsos_positivos():
    m = json.loads((RAIZ / "ml" / "models" / "metricas.json").read_text(encoding="utf-8"))
    assert m["teste"]["taxa_falsos_positivos_FPR"] < 0.15
    assert m["cumpre_meta_falsos_positivos"] is True


# ---------------------------------------------------------------- Segurança / validação
@pytest.mark.parametrize("valor", [0, -50, "abc"])
def test_ts01_valor_invalido_rejeitado(client, valor):
    assert client.post("/pedidos", json=pedido(valor=valor)).status_code == 422


def test_ts02_campos_obrigatorios(client):
    dados = pedido()
    del dados["fornecedor_nif"]
    assert client.post("/pedidos", json=dados).status_code == 422


def test_ts03_decisao_fora_da_lista_rejeitada(client):
    pid = client.post("/pedidos", json=pedido(valor=2400.0)).json()["id"]
    r = client.post(f"/pedidos/{pid}/decisao",
                    json={"auditor_id": "AUD_MARTA", "decisao": "APROVADO_AUTO", "justificacao": "x" * 5})
    assert r.status_code == 422


def test_ts04_decisao_sem_justificacao_rejeitada(client):
    pid = client.post("/pedidos", json=pedido(valor=2400.0)).json()["id"]
    r = client.post(f"/pedidos/{pid}/decisao",
                    json={"auditor_id": "AUD_MARTA", "decisao": "BLOQUEADO", "justificacao": "ok"})
    assert r.status_code == 422


def test_ts05_nao_decide_pedido_auto_aprovado(client):
    pid = client.post("/pedidos", json=pedido()).json()["id"]
    r = client.post(f"/pedidos/{pid}/decisao",
                    json={"auditor_id": "AUD_MARTA", "decisao": "BLOQUEADO", "justificacao": "Tentativa"})
    assert r.status_code == 400


def test_ts06_decisao_unica_nao_pode_ser_reescrita(client):
    pid = client.post("/pedidos", json=pedido(valor=2400.0)).json()["id"]
    corpo = {"auditor_id": "AUD_MARTA", "decisao": "BLOQUEADO", "justificacao": "Fraude"}
    assert client.post(f"/pedidos/{pid}/decisao", json=corpo).status_code == 200
    corpo["decisao"] = "APROVADO_HUMANO"
    assert client.post(f"/pedidos/{pid}/decisao", json=corpo).status_code == 400


def test_ts07_pedido_inexistente_404(client):
    r = client.post("/pedidos/99999/decisao",
                    json={"auditor_id": "AUD_MARTA", "decisao": "BLOQUEADO", "justificacao": "Teste"})
    assert r.status_code == 404


def test_ts08_injecao_sql_tratada_como_texto(client):
    malicioso = "501'; DROP TABLE pedidos_compra; --"
    r = client.post("/pedidos", json=pedido(fornecedor_nif=malicioso))
    assert r.status_code == 200
    assert r.json()["fornecedor_nif"] == malicioso
    assert client.get("/pedidos").status_code == 200   # tabela continua a existir


def test_ts09_campos_de_ia_nao_podem_ser_forjados_pelo_cliente(client):
    r = client.post("/pedidos", json=pedido(risk_score=0.0, estado="APROVADO_AUTO", valor=2400.0))
    # campos extra são ignorados: o estado é decidido pelo motor, não pelo requerente
    assert r.status_code == 200
    assert r.json()["estado"] == "RETIDO_AUDITORIA"
