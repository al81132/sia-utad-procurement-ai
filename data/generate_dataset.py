import json
import random
from datetime import datetime, timedelta
import pandas as pd
from faker import Faker

fake = Faker("pt_PT")
random.seed(42)

CATEGORIAS = ["Material Escritório", "Software/Licenças", "Hardware TI", "Consultoria", "Manutenção", "Logística"]
FORNECEDORES = [f"50{random.randint(1000000, 9999999)}" for _ in range(25)]
REQUERENTES = [f"EMP_{i:03d}" for i in range(1, 31)]
CENTROS_CUSTO = ["CC_IT", "CC_OPS", "CC_MKT", "CC_FIN", "CC_RH"]

def gerar_historico(n_normais=1750, n_fraudes=250):
    registos = []
    data_base = datetime(2026, 1, 1, 9, 0, 0)

    # 1. Gerar transações normais
    for i in range(n_normais):
        dt = data_base + timedelta(hours=random.randint(1, 4000))
        valor = round(random.uniform(25.0, 950.0), 2)
        if random.random() < 0.1:  # Algumas compras legítimas acima de 1000€
            valor = round(random.uniform(1000.0, 4500.0), 2)

        registos.append({
            "id_pedido": f"REQ-{10000 + i}",
            "requerente_id": random.choice(REQUERENTES),
            "fornecedor_nif": random.choice(FORNECEDORES),
            "categoria": random.choice(CATEGORIAS),
            "centro_custo": random.choice(CENTROS_CUSTO),
            "valor": valor,
            "data_hora": dt.isoformat(),
            "pedidos_mesmo_nif_48h": 0,
            "total_acumulado_nif_48h": valor,
            "desvio_media_categoria": round(random.uniform(0.5, 1.3), 2),
            "is_fraude": 0,
            "tipo_anomalia": "Normal"
        })

    # 2. Injetar Fracionamento de Faturas (múltiplos pedidos < 1000€ ao mesmo NIF em < 48h)
    idx = n_normais
    for _ in range(n_fraudes // 3):
        req = random.choice(REQUERENTES)
        nif = random.choice(FORNECEDORES)
        cat = random.choice(CATEGORIAS)
        cc = random.choice(CENTROS_CUSTO)
        dt_inicio = data_base + timedelta(hours=random.randint(1, 4000))
        acumulado = 0.0

        for j in range(3):
            dt = dt_inicio + timedelta(hours=j * random.randint(2, 8))
            valor = round(random.uniform(650.0, 980.0), 2)  # Logo abaixo do teto de 1000€
            acumulado += valor
            registos.append({
                "id_pedido": f"REQ-{10000 + idx}",
                "requerente_id": req,
                "fornecedor_nif": nif,
                "categoria": cat,
                "centro_custo": cc,
                "valor": valor,
                "data_hora": dt.isoformat(),
                "pedidos_mesmo_nif_48h": j + 1,
                "total_acumulado_nif_48h": round(acumulado, 2),
                "desvio_media_categoria": round(random.uniform(1.4, 2.2), 2),
                "is_fraude": 1,
                "tipo_anomalia": "Fracionamento de Fatura"
            })
            idx += 1

    df = pd.DataFrame(registos).sort_values("data_hora").reset_index(drop=True)
    df.to_csv("data/raw/compras_historicas.csv", index=False)
    print(f"Dataset gerado com sucesso: {len(df)} registos em data/raw/compras_historicas.csv")

def gerar_cenarios_demo():
    demo = [
        {
            "requerente_id": "EMP_004",
            "fornecedor_nif": FORNECEDORES[0],
            "categoria": "Material Escritório",
            "centro_custo": "CC_FIN",
            "valor": 145.50,
            "descricao": "Compra rotineira de papel e toners (Esperado: Auto-Aprovação)"
        },
        {
            "requerente_id": "EMP_012",
            "fornecedor_nif": FORNECEDORES[1],
            "categoria": "Software/Licenças",
            "centro_custo": "CC_IT",
            "valor": 2400.00,
            "descricao": "Compra legítima mas acima do teto de 1000€ (Esperado: Retido por Regra de Teto)"
        },
        {
            "requerente_id": "EMP_019",
            "fornecedor_nif": FORNECEDORES[2],
            "categoria": "Consultoria",
            "centro_custo": "CC_OPS",
            "valor": 890.00,
            "descricao": "Pedido 1 de possível fracionamento (Esperado: Baixo risco inicial)"
        },
        {
            "requerente_id": "EMP_019",
            "fornecedor_nif": FORNECEDORES[2],
            "categoria": "Consultoria",
            "centro_custo": "CC_OPS",
            "valor": 920.00,
            "descricao": "Pedido 2 ao mesmo NIF na mesma hora - Fracionamento (Esperado: Retido por Exceção)"
        }
    ]
    with open("data/demo/pedidos_demo.json", "w", encoding="utf-8") as f:
        json.dump(demo, f, indent=2, ensure_ascii=False)
    print("Cenários de demonstração guardados em data/demo/pedidos_demo.json")

if __name__ == "__main__":
    gerar_historico()
    gerar_cenarios_demo()