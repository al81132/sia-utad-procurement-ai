import json
from pathlib import Path

import requests
import streamlit as st
import pandas as pd

API_URL = "http://127.0.0.1:8000"
DEMO_PATH = Path(__file__).resolve().parents[1] / "data" / "demo" / "pedidos_demo.json"

st.set_page_config(page_title="SIA Procurement AI", layout="wide")
st.title("🛡️ Apoio à Decisão na Validação de Compras (Gestão por Exceção)")
st.caption("UTAD — Mestrado em Engenharia Informática | Sistemas de Informação Avançados")

# Barra lateral: Indicadores (KPIs) + Simulador de Falha IA (RNF04)
st.sidebar.header("📊 Indicadores em Tempo Real")
try:
    kpis = requests.get(f"{API_URL}/metricas/kpis", timeout=2).json()
    st.sidebar.metric("Total de Pedidos", kpis["total_pedidos"])
    st.sidebar.metric("Auto-Aprovados (STP)", f"{kpis['auto_aprovados_stp']} ({kpis['taxa_automacao_percent']}%)")
    st.sidebar.metric("Pendentes Auditoria", kpis["pendentes_auditoria"])
    st.sidebar.metric("Bloqueados pelo Auditor", kpis["bloqueados_auditor"])
except Exception as e:
    st.sidebar.error(f"⚠️ Sem ligação à API: {e}")

st.sidebar.divider()
st.sidebar.header("🤖 Componente de IA")
try:
    ia = requests.get(f"{API_URL}/ia/estado", timeout=2).json()
    if ia.get("modelo_carregado"):
        st.sidebar.success(f"Modelo ativo: `{ia['versao_modelo']}`")
        m = ia.get("metricas_teste", {})
        if m:
            st.sidebar.caption(
                f"Avaliação no conjunto de teste — falsos positivos: {m['fpr'] * 100:.1f}% · "
                f"fraudes detetadas: {m['recall'] * 100:.1f}% · precisão: {m['precisao'] * 100:.1f}%"
            )
        st.sidebar.caption(f"Limiar de exceção: score ≥ {ia['limiar_risco']:.0f}% ou valor ≥ 1000 €")
    else:
        st.sidebar.error("Modo FALLBACK: modelo não encontrado. Todos os pedidos vão para revisão manual.")
        st.sidebar.caption("Treinar com: `python -m ml.train_model`")
except Exception:
    st.sidebar.warning("Estado da IA indisponível")

st.sidebar.divider()
st.sidebar.header("⚙️ Controlo de Resiliência (RNF04)")
simular_falha = st.sidebar.checkbox("Simular Falha do Serviço de IA (Fallback)", value=False)

tab_auditor, tab_erp, tab_historico = st.tabs([
    "🕵️ Fila de Exceções (Auditor Marta)",
    "📝 Submeter Pedido (Simulador ERP)",
    "📋 Histórico Completo & Audit Trail"
])

with tab_auditor:
    st.subheader("Pedidos Retidos por Exceção (Requerem Supervisão Humana)")
    try:
        excecoes = requests.get(f"{API_URL}/pedidos/excecoes", timeout=2).json()
    except Exception:
        excecoes = []

    if not excecoes:
        st.success("✅ Nenhum pedido pendente na fila de exceções. Todos os pedidos rotineiros foram auto-aprovados!")
    else:
        for p in excecoes:
            with st.expander(f"🚨 Pedido #{p['id']} | {p['fornecedor_nif']} | {p['valor']:.2f} € — Motivo: {p['motivo_retencao']}", expanded=True):
                col1, col2, col3 = st.columns(3)

                with col1:
                    st.info("📄 **1. Dados Observados (ERP)**")
                    st.write(f"**Requerente:** `{p['requerente_id']}`")
                    st.write(f"**Fornecedor (NIF):** `{p['fornecedor_nif']}`")
                    st.write(f"**Categoria:** {p['categoria']}")
                    st.write(f"**Centro de Custo:** {p['centro_custo']}")
                    st.write(f"**Montante:** **{p['valor']:.2f} €**")
                    if p.get("descricao"):
                        st.write(f"**Descrição:** {p['descricao']}")

                with col2:
                    st.warning("⚙️ **2. Cálculos & Regras do Sistema**")
                    st.write(f"**Pedidos mesmo NIF (48h):** {p['pedidos_mesmo_nif_48h']}")
                    st.write(f"**Acumulado NIF (48h):** {p['total_acumulado_nif_48h']:.2f} €")
                    teto_txt = "❌ Violado (>= 1000€)" if p["violacao_regra_teto"] == 1 else "✅ Dentro do limite (< 1000€)"
                    st.write(f"**Regra Teto Financeiro:** {teto_txt}")

                with col3:
                    st.error("🤖 **3. Análise Preditiva (IA)**")
                    st.write(f"**Modo:** `{p['modo_ia']}`")
                    if p["risk_score"] is not None:
                        st.metric("Score de Risco", f"{p['risk_score']}%")
                    else:
                        st.metric("Score de Risco", "N/A (Fallback)")

                    razoes = json.loads(p["explicabilidade_json"]) if p.get("explicabilidade_json") else []
                    st.caption("Resultado produzido por IA — apoio à decisão, não decisão final.")
                    st.write("**Fatores Explicativos (XAI):**")
                    for r in razoes:
                        st.markdown(f"- {r}")

                st.divider()
                c_aud, c_just, c_btn1, c_btn3, c_btn2 = st.columns([1, 2, 1, 1, 1])
                auditor_nome = c_aud.text_input("ID Auditor", value="AUD_MARTA", key=f"aud_{p['id']}")
                justificacao = c_just.text_input("Justificação da Decisão", placeholder="Ex: Validado com fornecedor / Fracionamento confirmado", key=f"just_{p['id']}")

                if c_btn1.button("✅ Aprovar Manualmente", key=f"apr_{p['id']}", use_container_width=True):
                    if len(justificacao.strip()) < 3:
                        st.error("Escreve uma justificação antes de decidir.")
                    else:
                        requests.post(f"{API_URL}/pedidos/{p['id']}/decisao", timeout=2, json={
                            "auditor_id": auditor_nome,
                            "decisao": "APROVADO_HUMANO",
                            "justificacao": justificacao
                        })
                        st.rerun()

                if c_btn3.button("❓ Pedir Esclarecimento", key=f"esc_{p['id']}", use_container_width=True):
                    if len(justificacao.strip()) < 3:
                        st.error("Indica o que precisa de ser esclarecido.")
                    else:
                        requests.post(f"{API_URL}/pedidos/{p['id']}/decisao", timeout=2, json={
                            "auditor_id": auditor_nome,
                            "decisao": "ESCLARECIMENTO",
                            "justificacao": justificacao
                        })
                        st.rerun()

                if c_btn2.button("⛔ Bloquear Pedido", key=f"blq_{p['id']}", type="primary", use_container_width=True):
                    if len(justificacao.strip()) < 3:
                        st.error("Escreve uma justificação antes de bloquear.")
                    else:
                        requests.post(f"{API_URL}/pedidos/{p['id']}/decisao", timeout=2, json={
                            "auditor_id": auditor_nome,
                            "decisao": "BLOQUEADO",
                            "justificacao": justificacao
                        })
                        st.rerun()

with tab_erp:
    st.subheader("Simular Submissão de Pedido de Compra no ERP")
    col_form, col_demo = st.columns([2, 1])

    with col_form:
        with st.form("form_pedido"):
            req_id = st.text_input("ID Requerente", value="EMP_004")
            nif = st.text_input("NIF Fornecedor", value="501112223")
            cat = st.selectbox("Categoria", ["Material Escritório", "Software/Licenças", "Hardware TI", "Consultoria", "Manutenção", "Logística"])
            cc = st.selectbox("Centro de Custo", ["CC_FIN", "CC_IT", "CC_OPS", "CC_MKT", "CC_RH"])
            valor = st.number_input("Valor (€)", min_value=1.0, value=145.50, step=10.0)
            desc = st.text_input("Descrição", value="Compra rotineira de consumíveis")
            submeter = st.form_submit_button("Submeter Pedido ao Motor de Triagem")

            if submeter:
                res = requests.post(
                    f"{API_URL}/pedidos",
                    params={"simular_falha_ia": simular_falha},
                    timeout=2,
                    json={
                        "requerente_id": req_id,
                        "fornecedor_nif": nif,
                        "categoria": cat,
                        "centro_custo": cc,
                        "valor": valor,
                        "descricao": desc
                    }
                )
                if res.status_code == 200:
                    dados = res.json()
                    if dados["estado"] == "APROVADO_AUTO":
                        st.success(f"⚡ Pedido #{dados['id']} **AUTO-APROVADO (STP)**! Score de Risco: {dados['risk_score']}%")
                    else:
                        st.warning(f"🛑 Pedido #{dados['id']} **RETIDO PARA AUDITORIA**! Motivo: {dados['motivo_retencao']}")
                else:
                    st.error("Erro ao submeter pedido.")

    with col_demo:
        st.markdown("### 🎬 Cenários Rápidos de Demo")
        st.caption("Carrega os cenários preparados em `data/demo/pedidos_demo.json` com 1 clique:")
        if st.button("▶️ Executar Lote de Demonstração (4 Pedidos)", use_container_width=True):
            try:
                with open(DEMO_PATH, "r", encoding="utf-8") as f:
                    cenarios = json.load(f)
                for c in cenarios:
                    requests.post(f"{API_URL}/pedidos", params={"simular_falha_ia": simular_falha}, timeout=2, json=c)
                st.success("4 pedidos submetidos! Verifica a Fila de Exceções e os KPIs.")
                st.rerun()
            except Exception as e:
                st.error(f"Erro ao carregar demo: {e}")

with tab_historico:
    st.subheader("Registo Imutável de Decisões (Automáticas e Humanas)")
    try:
        todos = requests.get(f"{API_URL}/pedidos", timeout=2).json()
        if todos:
            df = pd.DataFrame(todos)[[
                "id", "requerente_id", "fornecedor_nif", "valor",
                "risk_score", "modo_ia", "estado", "motivo_retencao",
                "auditor_id", "justificacao_auditor"
            ]]
            st.dataframe(df, use_container_width=True)
        else:
            st.info("Ainda não existem pedidos registados.")
    except Exception:
        st.error("Não foi possível carregar o histórico.")