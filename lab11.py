import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import numpy as np

st.set_page_config(page_title="Dashboard NBA Games", layout="wide")

COLOR_PALETTE = {'primary': '#1E3A8A', 'secondary': '#059669', 'accent': '#F59E0B', 'danger': '#DC2626', 'background': '#F3F4F6'}

st.markdown(f"""<style>.main {{background-color: {COLOR_PALETTE['background']};}} .stMetric {{background-color: white; padding: 15px; border-radius: 5px;}} h1, h2, h3 {{color: {COLOR_PALETTE['primary']};}}</style>""", unsafe_allow_html=True)

@st.cache_data
def load_data(file_path='games_details.csv'):
    df = pd.read_csv(file_path)
    
    df['MIN'] = pd.to_numeric(df['MIN'], errors='coerce')
    df['PTS'] = pd.to_numeric(df['PTS'], errors='coerce')
    df['REB'] = pd.to_numeric(df['REB'], errors='coerce')
    df['AST'] = pd.to_numeric(df['AST'], errors='coerce')
    df['FG_PCT'] = pd.to_numeric(df['FG_PCT'], errors='coerce')
    df['FG3_PCT'] = pd.to_numeric(df['FG3_PCT'], errors='coerce')
    df['FT_PCT'] = pd.to_numeric(df['FT_PCT'], errors='coerce')
    
    df = df.dropna(subset=['MIN', 'PTS'])
    
    df['EFFICIENCY'] = (df['PTS'] + df['REB'] + df['AST'] + df['STL'] + df['BLK'] - 
                        (df['FGA'] - df['FGM']) - (df['FTA'] - df['FTM']) - df['TO'])
    
    def classify_performance(pts):
        if pts >= 30: return 'Excelente'
        elif pts >= 20: return 'Bueno'
        elif pts >= 10: return 'Regular'
        else: return 'Bajo'
    
    df['PERFORMANCE'] = df['PTS'].apply(classify_performance)
    
    df['IS_STARTER'] = df['START_POSITION'].notna()
    
    return df

@st.cache_resource
def train_models(df):
    if len(df) < 50:
        return {}
    
    df_clean = df.dropna(subset=['MIN', 'FGM', 'FGA', 'REB', 'AST', 'PTS'])
    
    X = df_clean[['MIN', 'FGM', 'FGA', 'REB', 'AST']].values
    y = df_clean['PTS'].values
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    models = {
        'Regresion Lineal': LinearRegression(),
        'Random Forest': RandomForestRegressor(n_estimators=50, random_state=42),
        'Arbol de Decision': DecisionTreeRegressor(random_state=42)
    }
    
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        results[name] = {
            'mse': mean_squared_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'r2': r2_score(y_test, y_pred),
            'y_test': y_test,
            'y_pred': y_pred
        }
    return results

df = load_data()

if df.empty:
    st.error("No se pudo cargar el archivo games_details.csv")
    st.stop()

with st.sidebar:
    st.title("Controles")
    st.subheader("Filtros")
    
    teams = st.multiselect("Equipos", options=sorted(df['TEAM_ABBREVIATION'].unique()), default=sorted(df['TEAM_ABBREVIATION'].unique())[:5] if len(df['TEAM_ABBREVIATION'].unique()) > 5 else sorted(df['TEAM_ABBREVIATION'].unique()))
    
    performance = st.multiselect("Nivel de Desempeno", options=['Excelente', 'Bueno', 'Regular', 'Bajo'], default=['Excelente', 'Bueno', 'Regular', 'Bajo'])
    
    min_pts = st.slider("Puntos minimos", 0, int(df['PTS'].max()), 0)
    min_minutes = st.slider("Minutos minimos", 0, int(df['MIN'].max()), 0)
    
    st.subheader("Visualizaciones")
    show_scoring = st.checkbox("Analisis de Anotacion", value=True)
    show_efficiency = st.checkbox("Analisis de Eficiencia", value=True)
    show_teams = st.checkbox("Analisis por Equipos", value=True)
    show_players = st.checkbox("Analisis de Jugadores", value=True)
    show_shooting = st.checkbox("Analisis de Tiro", value=True)
    
    st.subheader("Modelos ML")
    models_to_compare = st.multiselect("Comparar modelos", ['Regresion Lineal', 'Random Forest', 'Arbol de Decision'], default=['Regresion Lineal', 'Random Forest'])

mask = ((df['TEAM_ABBREVIATION'].isin(teams)) & (df['PERFORMANCE'].isin(performance)) & 
        (df['PTS'] >= min_pts) & (df['MIN'] >= min_minutes))
filtered_df = df[mask]

st.title("Dashboard NBA Games Analytics")
st.markdown("### Analisis detallado de estadisticas de juegos NBA")

if filtered_df.empty:
    st.warning("No hay datos con los filtros seleccionados")
    st.stop()

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Total Registros", len(filtered_df))
col2.metric("Jugadores Unicos", filtered_df['PLAYER_NAME'].nunique())
col3.metric("Promedio Puntos", f"{filtered_df['PTS'].mean():.1f}")
col4.metric("Promedio Eficiencia", f"{filtered_df['EFFICIENCY'].mean():.1f}")
col5.metric("Juegos Analizados", filtered_df['GAME_ID'].nunique())

st.markdown("---")

if show_scoring:
    st.subheader("Analisis de Anotacion")
    col1, col2 = st.columns(2)
    
    with col1:
        perf_counts = filtered_df['PERFORMANCE'].value_counts()
        fig1 = px.pie(values=perf_counts.values, names=perf_counts.index,
                     title='Distribucion de Nivel de Desempeno',
                     color_discrete_sequence=[COLOR_PALETTE['primary'], COLOR_PALETTE['secondary'], 
                                            COLOR_PALETTE['accent'], COLOR_PALETTE['danger']])
        st.plotly_chart(fig1, use_container_width=True)
    
    with col2:
        top_scorers = filtered_df.groupby('PLAYER_NAME')['PTS'].sum().sort_values(ascending=False).head(15)
        fig2 = px.bar(x=top_scorers.values, y=top_scorers.index, orientation='h',
                     title='Top 15 Anotadores',
                     labels={'x': 'Puntos Totales', 'y': 'Jugador'},
                     color_discrete_sequence=[COLOR_PALETTE['primary']])
        st.plotly_chart(fig2, use_container_width=True)

if show_efficiency:
    st.subheader("Analisis de Eficiencia")
    col1, col2 = st.columns(2)
    
    with col1:
        fig3 = px.scatter(filtered_df, x='MIN', y='PTS', color='PERFORMANCE',
                         title='Minutos vs Puntos',
                         labels={'MIN': 'Minutos Jugados', 'PTS': 'Puntos'},
                         color_discrete_map={'Excelente': COLOR_PALETTE['primary'], 
                                           'Bueno': COLOR_PALETTE['secondary'],
                                           'Regular': COLOR_PALETTE['accent'],
                                           'Bajo': COLOR_PALETTE['danger']})
        st.plotly_chart(fig3, use_container_width=True)
    
    with col2:
        top_efficiency = filtered_df.groupby('PLAYER_NAME')['EFFICIENCY'].mean().sort_values(ascending=False).head(15)
        fig4 = px.bar(x=top_efficiency.values, y=top_efficiency.index, orientation='h',
                     title='Top 15 Jugadores por Eficiencia',
                     labels={'x': 'Eficiencia Promedio', 'y': 'Jugador'},
                     color_discrete_sequence=[COLOR_PALETTE['secondary']])
        st.plotly_chart(fig4, use_container_width=True)

if show_teams:
    st.subheader("Analisis por Equipos")
    col1, col2 = st.columns(2)
    
    with col1:
        team_stats = filtered_df.groupby('TEAM_ABBREVIATION').agg({
            'PTS': 'mean',
            'REB': 'mean',
            'AST': 'mean'
        }).sort_values('PTS', ascending=False).head(15)
        
        fig5 = px.bar(team_stats, x=team_stats.index, y=['PTS', 'REB', 'AST'],
                     title='Estadisticas Promedio por Equipo',
                     labels={'value': 'Promedio', 'variable': 'Estadistica'},
                     barmode='group')
        st.plotly_chart(fig5, use_container_width=True)
    
    with col2:
        team_efficiency = filtered_df.groupby('TEAM_ABBREVIATION')['EFFICIENCY'].mean().sort_values(ascending=False).head(15)
        fig6 = px.bar(x=team_efficiency.index, y=team_efficiency.values,
                     title='Eficiencia Promedio por Equipo',
                     labels={'x': 'Equipo', 'y': 'Eficiencia'},
                     color_discrete_sequence=[COLOR_PALETTE['accent']])
        st.plotly_chart(fig6, use_container_width=True)

if show_players:
    st.subheader("Analisis de Jugadores")
    col1, col2 = st.columns(2)
    
    with col1:
        player_games = filtered_df['PLAYER_NAME'].value_counts().head(15)
        fig7 = px.bar(x=player_games.values, y=player_games.index, orientation='h',
                     title='Jugadores con Mas Apariciones',
                     labels={'x': 'Numero de Juegos', 'y': 'Jugador'},
                     color_discrete_sequence=[COLOR_PALETTE['primary']])
        st.plotly_chart(fig7, use_container_width=True)
    
    with col2:
        starter_counts = filtered_df['IS_STARTER'].value_counts()
        fig8 = px.pie(values=starter_counts.values, 
                     names=['Titular' if x else 'Suplente' for x in starter_counts.index],
                     title='Distribucion Titulares vs Suplentes',
                     color_discrete_sequence=[COLOR_PALETTE['primary'], COLOR_PALETTE['secondary']])
        st.plotly_chart(fig8, use_container_width=True)

if show_shooting:
    st.subheader("Analisis de Tiro")
    col1, col2 = st.columns(2)
    
    with col1:
        fig9 = px.scatter(filtered_df, x='FG_PCT', y='PTS', color='TEAM_ABBREVIATION',
                         title='Porcentaje de Tiro vs Puntos',
                         labels={'FG_PCT': 'Porcentaje de Tiro de Campo', 'PTS': 'Puntos'})
        st.plotly_chart(fig9, use_container_width=True)
    
    with col2:
        fig10 = px.histogram(filtered_df, x='FG3_PCT', nbins=30,
                           title='Distribucion de Porcentaje de Tiros de 3',
                           labels={'FG3_PCT': 'Porcentaje de Tiros de 3'},
                           color_discrete_sequence=[COLOR_PALETTE['secondary']])
        st.plotly_chart(fig10, use_container_width=True)

st.markdown("---")
st.subheader("Modelos de Prediccion de Puntos")

if len(filtered_df) >= 50:
    results = train_models(filtered_df)
    
    if results:
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("Comparacion de Metricas")
            comparison_data = []
            for model_name in models_to_compare:
                if model_name in results:
                    comparison_data.append({
                        'Modelo': model_name,
                        'MSE': results[model_name]['mse'],
                        'RMSE': results[model_name]['rmse'],
                        'R2 Score': results[model_name]['r2']
                    })
            
            if comparison_data:
                comparison_df = pd.DataFrame(comparison_data)
                st.dataframe(comparison_df, use_container_width=True)
                
                fig_comp = px.bar(comparison_df, x='Modelo', y=['RMSE', 'R2 Score'],
                                 title='Comparacion de Metricas entre Modelos',
                                 barmode='group')
                st.plotly_chart(fig_comp, use_container_width=True)
        
        with col2:
            if models_to_compare:
                selected_model = st.selectbox("Seleccionar modelo para ver predicciones", models_to_compare)
                if selected_model in results:
                    y_test = results[selected_model]['y_test']
                    y_pred = results[selected_model]['y_pred']
                    
                    fig_pred = px.scatter(x=y_test, y=y_pred,
                                        labels={'x': 'Valores Reales', 'y': 'Valores Predichos'},
                                        title=f'Predicciones vs Reales - {selected_model}',
                                        color_discrete_sequence=[COLOR_PALETTE['primary']])
                    fig_pred.add_trace(go.Scatter(x=[y_test.min(), y_test.max()],
                                                 y=[y_test.min(), y_test.max()],
                                                 mode='lines',
                                                 name='Linea Ideal',
                                                 line=dict(color=COLOR_PALETTE['danger'], dash='dash')))
                    st.plotly_chart(fig_pred, use_container_width=True)
else:
    st.warning("No hay suficientes datos para entrenar los modelos")

st.markdown("---")
st.subheader("Datos Filtrados")
display_cols = ['PLAYER_NAME', 'TEAM_ABBREVIATION', 'MIN', 'PTS', 'REB', 'AST', 'FG_PCT', 'EFFICIENCY', 'PERFORMANCE']
st.dataframe(filtered_df[display_cols].head(50), use_container_width=True)