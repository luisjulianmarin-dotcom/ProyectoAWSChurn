"""Inferencia del modelo de churn empaquetado. Solo biblioteca estándar: sirve tal cual en AWS Lambda.

Contrato de entrada (un dict por cliente, valores ya limpios y en las unidades indicadas):
    uso_horas_mes     horas promedio de uso por mes (None si no hay dato)
    antiguedad_meses  meses entre la fecha de alta y la fecha de corte
    tickets_soporte   número total de tickets (0 si no tiene)
    engagement        puntaje en escala 0-1 (None si no hay dato)
    plan              "basico", "estandar" o "premium"
El modelo imputa y escala internamente. NO MODIFICAR."""
import math, pickle

def cargar(ruta="modelo_churn.pkl"):
    with open(ruta, "rb") as f:
        return pickle.load(f)

def probabilidad_churn(modelo, cliente):
    if cliente["plan"] not in modelo["planes"]:
        raise ValueError(f"plan no reconocido: {cliente['plan']!r}; se espera uno de {modelo['planes']}")
    z = modelo["intercepto"] + modelo["pesos"]["plan_" + cliente["plan"]]
    for v in modelo["variables_numericas"]:
        x = cliente.get(v)
        if x is None or (isinstance(x, float) and math.isnan(x)):
            x = modelo["mediana_imputacion"][v]
        z += modelo["pesos"][v] * (float(x) - modelo["media"][v]) / modelo["desviacion"][v]
    return 1.0 / (1.0 + math.exp(-z))

def predecir(modelo, cliente):
    p = probabilidad_churn(modelo, cliente)
    return {"probabilidad_churn": p, "churn_predicho": int(p >= modelo["umbral"])}
