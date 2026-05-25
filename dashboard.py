import streamlit as st
import pandas as pd

st.title("Dashboard Pipeline CU Venta")

df = pd.read_csv(
    "data/postprocessed/output_tlv.csv"
)

st.subheader(
    "Distribucion de Grupos de Ejecucion"
)

st.bar_chart(
    df["grupo_ejec_tlv"]
    .value_counts()
    .sort_index()
)

st.subheader(
    "Top 20 Clientes por Puntuacion TLV"
)

st.dataframe(
    df[
        [
            "codunicocli",
            "prob",
            "puntuacion_tlv",
            "grupo_ejec_tlv"
        ]
    ]
    .sort_values(
        "puntuacion_tlv",
        ascending=False
    )
    .head(20)
)