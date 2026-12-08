import os
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import plotly.express as px
import requests
from scipy.stats import poisson
import streamlit as st
from supabase import create_client
from dotenv import load_dotenv

load_dotenv()

def get_secret(key):
    try:
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return os.getenv(key, "").strip()

ODDS_API_KEY = get_secret("ODDS_API_KEY")
SUPABASE_URL = get_secret("SUPABASE_URL")
SUPABASE_KEY = get_secret("SUPABASE_KEY")

st.set_page_config(page_title="BetAnalyzer Pro", page_icon="⚽", layout="wide")

def get_supabase():
    if not SUPABASE_URL or not SUPABASE_KEY:
        return None
    try:
        return create_client(SUPABASE_URL, SUPABASE_KEY)
    except Exception as e:
        st.error(f"Error conectando a Supabase: {e}")
        return None

supabase = get_supabase()

LIGAS_API = {
    "Champions League": "soccer_uefa_champs_league",
    "LaLiga": "soccer_spain_la_liga",
    "LaLiga Hypermotion": "soccer_spain_segunda_division",
    "Premier League": "soccer_epl",
    "Europa League": "soccer_uefa_europa_league",
    "Conference League": "soccer_uefa_europa_conference_league",
}

@st.cache_data(ttl=21600)
def obtener_partidos_reales(liga_nombre):
    if not ODDS_API_KEY:
        return [], "Falta ODDS_API_KEY en Secrets"

    sport_key = LIGAS_API[liga_nombre]
    url = f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds"
    params = {
        "apiKey": ODDS_API_KEY,
        "regions": "eu",
        "markets": "h2h,totals",
        "oddsFormat": "decimal",
    }
    try:
        resp = requests.get(url, params=params, timeout=10)
        restantes = resp.headers.get("x-requests-remaining", "?")
        if resp.status_code != 200:
            return [], f"Aviso API ({resp.status_code}): {resp.text}"

        data = resp.json()
        ahora = datetime.now(timezone.utc)
        limite = ahora + timedelta(days=7)
        partidos = []

        for ev in data:
            inicio = datetime.fromisoformat(ev["commence_time"].replace("Z", "+00:00"))
            if not (ahora <= inicio <= limite):
                continue

            local = ev["home_team"]
            visitante = ev["away_team"]
            bms = ev.get("bookmakers", [])
            if not bms:
                continue

            bm_elegida = next((b for b in bms if b["key"] == "bet365"), bms[0])
            casa_nombre = bm_elegida.get("title", "Mercado EU")

            mercados_api = {m["key"]: m["outcomes"] for m in bm_elegida.get("markets", [])}
            cuotas = {"1": None, "X": None, "2": None, "O15": None, "O25": None}

            for out in mercados_api.get("h2h", []):
                if out["name"] == local:
                    cuotas["1"] = float(out["price"])
                elif out["name"] == visitante:
                    cuotas["2"] = float(out["price"])
                elif out["name"].lower() == "draw":
                    cuotas["X"] = float(out["price"])

            totals_list = mercados_api.get("totals", [])
            if not totals_list:
                for b in bms:
                    m_temp = {m["key"]: m["outcomes"] for m in b.get("markets", [])}
                    if "totals" in m_temp:
                        totals_list = m_temp["totals"]
                        break

            for out in totals_list:
                if out["name"] == "Over":
                    if out.get("point") == 1.5:
                        cuotas["O15"] = float(out["price"])
                    elif out.get("point") == 2.5:
                        cuotas["O25"] = float(out["price"])

            if cuotas["1"] and cuotas["X"] and cuotas["2"]:
                p_imp_1 = 1 / cuotas["1"]
                p_imp_x = 1 / cuotas["X"]
                p_imp_2 = 1 / cuotas["2"]
                margen = p_imp_1 + p_imp_x + p_imp_2
                cuotas["1X"] = round(1 / ((p_imp_1 + p_imp_x) / margen * 1.04), 2)
                cuotas["X2"] = round(1 / ((p_imp_2 + p_imp_x) / margen * 1.04), 2)

                partidos.append({
                    "competicion": liga_nombre,
                    "fecha": inicio.astimezone().strftime("%Y-%m-%d %H:%M"),
                    "local": local,
                    "visitante": visitante,
                    "casa": casa_nombre,
                    "cuotas": cuotas,
                })

        return partidos, f"Créditos API restantes este mes: {restantes} (Caché activa 6h)"
    except Exception as e:
        return [], f"Error de conexión: {e}"

def analizar_desde_cuotas(cuotas_b365):
    p1_raw = 1 / cuotas_b365["1"]
    px_raw = 1 / cuotas_b365["X"]
    p2_raw = 1 / cuotas_b365["2"]
    suma_1x2 = p1_raw + px_raw + p2_raw

    p_1 = p1_raw / suma_1x2
    p_x = px_raw / suma_1x2
    p_2 = p2_raw / suma_1x2
    p_1x = p_1 + p_x
    p_x2 = p_2 + p_x

    if cuotas_b365.get("O25"):
        p_o25 = min(0.85, max(0.20, (1 / cuotas_b365["O25"]) * 0.94))
    else:
        p_o25 = 0.52

    total_xg = 1.8 + (p_o25 * 1.7)
    ratio_loc = p_1 / (p_1 + p_2)
    xg_loc = round(total_xg * (0.35 + 0.45 * ratio_loc), 2)
    xg_vis = round(total_xg - xg_loc, 2)

    prob_loc = [poisson.pmf(i, xg_loc) for i in range(7)]
    prob_vis = [poisson.pmf(i, xg_vis) for i in range(7)]
    matriz = np.outer(prob_loc, prob_vis)

    p_under_15 = matriz[0,0] + matriz[1,0] + matriz[0,1]
    p_over_15 = 1 - p_under_15
    p_under_25 = p_under_15 + matriz[2,0] + matriz[0,2] + matriz[1,1]
    p_over_25 = 1 - p_under_25

    mercados = [
        {"Mercado": "Gana Local (1)", "Prob_Real": p_1, "Cuota": cuotas_b365["1"]},
        {"Mercado": "Empate (X)", "Prob_Real": p_x, "Cuota": cuotas_b365["X"]},
        {"Mercado": "Gana Visitante (2)", "Prob_Real": p_2, "Cuota": cuotas_b365["2"]},
        {"Mercado": "Doble Oportunidad 1X", "Prob_Real": p_1x, "Cuota": cuotas_b365["1X"]},
        {"Mercado": "Doble Oportunidad X2", "Prob_Real": p_x2, "Cuota": cuotas_b365["X2"]},
    ]
    if cuotas_b365.get("O15"):
        mercados.append({"Mercado": "Más de 1.5 Goles", "Prob_Real": p_over_15, "Cuota": cuotas_b365["O15"]})
    if cuotas_b365.get("O25"):
        mercados.append({"Mercado": "Más de 2.5 Goles", "Prob_Real": p_over_25, "Cuota": cuotas_b365["O25"]})

    df_m = pd.DataFrame(mercados)
    df_m["Prob_Cuota"] = 1 / df_m["Cuota"]
    df_m["Valor_EV_%"] = ((df_m["Prob_Real"] * df_m["Cuota"]) - 1) * 100
    df_m["Tipo_Recomendado"] = df_m.apply(
        lambda r: "🔥 Value Bet (Simple)" if r["Valor_EV_%"] > 2.5 else ("🛡️ Alta Fiabilidad (Combinada)" if r["Prob_Real"] >= 0.72 else "Neutro"),
        axis=1
    )
    return df_m, xg_loc, xg_vis

st.title("⚽ BetAnalyzer Pro — Mesa de Análisis y Bankroll")

if "carrito_combi" not in st.session_state:
    st.session_state.carrito_combi = []

tab1, tab2 = st.tabs(["📊 Mesa de Análisis (Próximos 7 días)", "💰 Seguimiento de Apuestas y Bankroll"])

with tab1:
    col_izq, col_der = st.columns([2.2, 1])

    with col_izq:
        c_lig, c_btn = st.columns([2, 1])
        liga_sel = c_lig.selectbox("Competición:", list(LIGAS_API.keys()))
        if c_btn.button("🔄 Forzar Actualización"):
            st.cache_data.clear()
            st.rerun()

        partidos_reales, info_api = obtener_partidos_reales(liga_sel)
        st.caption(f"📡 {info_api}")

        if not partidos_reales:
            st.info(f"No hay partidos programados para **{liga_sel}** en los próximos 7 días.")
        else:
            for idx, p in enumerate(partidos_reales):
                nombre_partido = f"{p['local']} vs {p['visitante']}"
                with st.expander(f"🏆 {p['competicion']} | {nombre_partido} ({p['fecha']})", expanded=(idx < 2)):
                    df_res, xg_l, xg_v = analizar_desde_cuotas(p["cuotas"])
                    st.caption(f"Ref. Cuotas: **{p['casa']}** | Goles Esperados (xG): **{p['local']} {xg_l}** - **{xg_v} {p['visitante']}**")

                    df_vista = df_res.copy()
                    df_vista["Prob_Real"] = (df_vista["Prob_Real"] * 100).round(1).astype(str) + "%"
                    df_vista["Prob_Cuota"] = (df_vista["Prob_Cuota"] * 100).round(1).astype(str) + "%"
                    df_vista["Valor_EV_%"] = df_vista["Valor_EV_%"].round(1).astype(str) + "%"
                    st.dataframe(df_vista, hide_index=True)

                    c1, c2 = st.columns([2, 1])
                    mercado_elegido = c1.selectbox("Elegir mercado para apostar:", df_res["Mercado"].tolist(), key=f"sel_{liga_sel}_{idx}")
                    fila_m = df_res[df_res["Mercado"] == mercado_elegido].iloc[0]
                    if c2.button(f"➕ Añadir (@{fila_m['Cuota']})", key=f"btn_{liga_sel}_{idx}"):
                        st.session_state.carrito_combi.append({
                            "competicion": p["competicion"],
                            "fecha": p["fecha"],
                            "evento": nombre_partido,
                            "seleccion": mercado_elegido,
                            "cuota": float(fila_m["Cuota"]),
                            "prob": float(fila_m["Prob_Real"])
                        })
                        st.rerun()

    with col_der:
        st.subheader("🎟️ Boleto de Apuesta")
        if not st.session_state.carrito_combi:
            st.info("Selecciona mercados a la izquierda para crear una apuesta simple o combinada.")
        else:
            cuota_total = 1.0
            prob_total = 1.0
            for i, item in enumerate(st.session_state.carrito_combi):
                st.write(f"**{i+1}. {item['evento']}**")
                st.caption(f"{item['seleccion']} — Cuota: **{item['cuota']}**")
                cuota_total *= item["cuota"]
                prob_total *= item["prob"]

            cuota_total = round(cuota_total, 2)
            prob_conjunta = round(prob_total * 100, 1)
            tipo = "Simple" if len(st.session_state.carrito_combi) == 1 else f"Combinada ({len(st.session_state.carrito_combi)} sel.)"

            st.divider()
            st.metric("Cuota Total", f"@{cuota_total}", f"Prob. Acierto Estimada: {prob_conjunta}%")

            importe = st.number_input("Importe a apostar (€):", min_value=0.10, value=1.00, step=0.25, format="%.2f")
            st.write(f"Ganancia potencial: **{round(importe * cuota_total, 2)} €** (Neto: +{round(importe * (cuota_total - 1), 2)} €)")

            col_b1, col_b2 = st.columns(2)
            if col_b1.button("💾 Guardar Apuesta", type="primary"):
                if supabase:
                    try:
                        eventos_txt = " + ".join([x["evento"] for x in st.session_state.carrito_combi])
                        selecciones_txt = " | ".join([f"{x['evento']}: {x['seleccion']}" for x in st.session_state.carrito_combi])
                        comp_txt = st.session_state.carrito_combi[0]["competicion"] if len(st.session_state.carrito_combi) == 1 else "Combinada"

                        supabase.table("mis_apuestas").insert({
                            "fecha_partido": datetime.now(timezone.utc).isoformat(),
                            "competicion": comp_txt,
                            "evento": eventos_txt,
                            "tipo_apuesta": tipo,
                            "seleccion": selecciones_txt,
                            "cuota": float(cuota_total),
                            "importe": float(importe),
                            "estado": "Pendiente",
                            "beneficio_neto": 0.0
                        }).execute()
                        st.session_state.carrito_combi = []
                        st.success("¡Apuesta guardada!")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error al guardar en Supabase: {e}")

            if col_b2.button("🗑️ Vaciar"):
                st.session_state.carrito_combi = []
                st.rerun()

with tab2:
    if not supabase:
        st.warning("No se detectaron claves de Supabase en Secrets")
    else:
        col_bk, _ = st.columns([1, 2])
        bankroll_inicial = col_bk.number_input("🏦 Bankroll Inicial (€):", min_value=0.0, value=2.71, step=0.50, format="%.2f")

        st.subheader("⚡ Apunte Rápido (3 datos y listo)")
        with st.form("apunte_rapido", clear_on_submit=True):
            c1, c2, c3, c4, c5 = st.columns([3, 1, 1, 1.2, 1])
            r_apuesta = c1.text_input("¿Qué apostaste?", placeholder="Ej: Madrid gana + Over 1.5")
            r_cuota = c2.number_input("Cuota", min_value=1.01, value=1.85, step=0.05, format="%.2f")
            r_imp = c3.number_input("Importe (€)", min_value=0.10, value=0.50, step=0.10, format="%.2f")
            r_est = c4.selectbox("Estado", ["Pendiente", "Ganada", "Perdida", "Nula"])
            c5.write("")
            c5.write("")
            enviado = c5.form_submit_button("➕ Guardar", type="primary")

            if enviado:
                if not r_apuesta.strip():
                    st.warning("Escribe qué apostaste en el primer cuadro.")
                else:
                    try:
                        neto = round(r_imp * (r_cuota - 1), 2) if r_est == "Ganada" else (-round(r_imp, 2) if r_est == "Perdida" else 0.0)
                        supabase.table("mis_apuestas").insert({
                            "fecha_partido": datetime.now(timezone.utc).isoformat(),
                            "competicion": "General",
                            "evento": r_apuesta.strip(),
                            "tipo_apuesta": "Rápida",
                            "seleccion": r_apuesta.strip(),
                            "cuota": float(r_cuota),
                            "importe": float(r_imp),
                            "estado": r_est,
                            "beneficio_neto": float(neto)
                        }).execute()
                        st.success("¡Guardada!")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error al guardar en Supabase: {e}")

        try:
            datos = supabase.table("mis_apuestas").select("*").order("id", desc=True).execute().data
        except Exception as e:
            st.error(f"Error leyendo base de datos: {e}")
            datos = []

        if not datos:
            st.metric("💰 Saldo Actual", f"{bankroll_inicial:.2f} €", "0.00 €")
            st.info("Aún no tienes apuestas registradas. Usa la barra de arriba para apuntar tu primera apuesta en 5 segundos.")
        else:
            df = pd.DataFrame(datos)
            df["fecha_creacion"] = pd.to_datetime(df["fecha_creacion"])

            resueltas = df[df["estado"].isin(["Ganada", "Perdida", "Nula"])]
            apostado = resueltas["importe"].sum()
            beneficio = resueltas["beneficio_neto"].sum()
            saldo_actual = round(bankroll_inicial + beneficio, 2)
            yield_pct = (beneficio / apostado * 100) if apostado > 0 else 0
            aciertos = len(resueltas[resueltas["estado"] == "Ganada"])
            winrate = (aciertos / len(resueltas) * 100) if len(resueltas) > 0 else 0

            st.divider()
            m0, m1, m2, m3, m4 = st.columns(5)
            m0.metric("💰 Saldo Actual", f"{saldo_actual:.2f} €", f"{round(beneficio, 2)} €")
            m1.metric("Beneficio Neto", f"{round(beneficio, 2)} €")
            m2.metric("Yield", f"{round(yield_pct, 1)} %")
            m3.metric("% Acierto", f"{round(winrate, 1)} %")
            m4.metric("Total Apostado", f"{round(apostado, 2)} €")

            st.subheader("📋 Mis Apuestas (Haz clic en Estado para cambiarlo o marca la casilla para borrar)")
            df_edit = df[["id", "evento", "cuota", "importe", "estado", "beneficio_neto"]].copy()
            df_edit["Borrar"] = False

            editado = st.data_editor(
                df_edit,
                hide_index=True,
                disabled=["id", "beneficio_neto"],
                column_config={
                    "id": st.column_config.NumberColumn("ID", width="small"),
                    "evento": st.column_config.TextColumn("Apuesta / Partido", width="large"),
                    "cuota": st.column_config.NumberColumn("Cuota", format="%.2f", width="small"),
                    "importe": st.column_config.NumberColumn("Importe (€)", format="%.2f", width="small"),
                    "estado": st.column_config.SelectboxColumn("Estado", options=["Pendiente", "Ganada", "Perdida", "Nula"], width="medium"),
                    "beneficio_neto": st.column_config.NumberColumn("Neto (€)", format="%.2f", width="small"),
                    "Borrar": st.column_config.CheckboxColumn("Borrar", width="small"),
                },
                key="tabla_apuestas"
            )

            if st.button("💾 Aplicar Cambios / Borrados de la Tabla"):
                try:
                    for _, row in editado.iterrows():
                        apuesta_id = int(row["id"])
                        if row["Borrar"]:
                            supabase.table("mis_apuestas").delete().eq("id", apuesta_id).execute()
                        else:
                            est = row["estado"]
                            cuo = float(row["cuota"])
                            imp = float(row["importe"])
                            neto = round(imp * (cuo - 1), 2) if est == "Ganada" else (-round(imp, 2) if est == "Perdida" else 0.0)
                            supabase.table("mis_apuestas").update({
                                "evento": row["evento"],
                                "cuota": cuo,
                                "importe": imp,
                                "estado": est,
                                "beneficio_neto": float(neto)
                            }).eq("id", apuesta_id).execute()
                    st.success("¡Tabla actualizada!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Error actualizando tabla: {e}")

            if not resueltas.empty:
                df_graf = resueltas.sort_values("id").copy()
                df_graf["Evolucion_Saldo"] = bankroll_inicial + df_graf["beneficio_neto"].cumsum()
                fig = px.line(df_graf, x="fecha_creacion", y="Evolucion_Saldo", markers=True, title="Evolución de tu Bankroll (€)")
                st.plotly_chart(fig)
