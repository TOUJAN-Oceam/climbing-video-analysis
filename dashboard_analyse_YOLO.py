import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# 1. Chargement des données
print("Chargement des données CSV...")
df = pd.read_csv("donnees_grimpe.csv", sep=';', decimal=',')

# On retire les lignes où le bassin n'a pas été détecté (si tu es sorti du cadre)
df = df.dropna(subset=['Bassin_X', 'Bassin_Y'])

# 2. Lissage des coordonnées (Moyenne mobile sur 3 frames pour gommer le "bruit" de l'IA)
fenetre = 3
df['Bassin_X_lisse'] = df['Bassin_X'].rolling(window=fenetre, center=True).mean()
df['Bassin_Y_lisse'] = df['Bassin_Y'].rolling(window=fenetre, center=True).mean()

# 3. Calcul de la Vitesse
# La vitesse est la distance parcourue divisée par le temps écoulé
df['dt'] = df['Temps_sec'].diff()
df['dx'] = df['Bassin_X_lisse'].diff()
df['dy'] = df['Bassin_Y_lisse'].diff()

# Formule de la vitesse vectorielle : V = sqrt(Vx^2 + Vy^2)
df['Vitesse_px_sec'] = np.sqrt(df['dx']**2 + df['dy']**2) / df['dt']

# On lisse légèrement la vitesse pour une courbe plus propre
df['Vitesse_px_sec'] = df['Vitesse_px_sec'].rolling(window=fenetre, center=True).mean()

# 4. Création du Dashboard interactif avec Plotly
fig = make_subplots(
    rows=2, cols=1,
    subplot_titles=(
        "1. Profil de Vitesse (Fluidité et Temps morts)",
        "2. Trajectoire sur le mur (Le point (0,0) est en haut à gauche)"
    ),
    vertical_spacing=0.15
)

# Graphique 1 : La courbe de vitesse (Rouge)
fig.add_trace(go.Scatter(
    x=df['Temps_sec'], 
    y=df['Vitesse_px_sec'],
    mode='lines', 
    name='Vitesse (px/s)', 
    line=dict(color='firebrick', width=2.5),
    hovertemplate="Temps: %{x}s<br>Vitesse: %{y:.0f} px/s<extra></extra>"
), row=1, col=1)

# Graphique 2 : La trajectoire 2D (Colorée selon le temps)
fig.add_trace(go.Scatter(
    x=df['Bassin_X_lisse'], 
    y=df['Bassin_Y_lisse'],
    mode='lines+markers', 
    name='Trajectoire',
    marker=dict(
        size=5, 
        color=df['Temps_sec'], # La couleur change avec le temps
        colorscale='Viridis', 
        showscale=True, 
        colorbar=dict(title="Temps (s)", x=1.05)
    ),
    line=dict(color='lightgray', width=1),
    hovertemplate="X: %{x:.0f}, Y: %{y:.0f}<br>Temps: %{marker.color}s<extra></extra>"
), row=2, col=1)

# Mise en forme finale
# TRÈS IMPORTANT : Inverser l'axe Y du graphique 2 car sur une vidéo, le pixel Y=0 est en HAUT de l'écran !
fig.update_yaxes(autorange="reversed", row=2, col=1) 

fig.update_layout(
    height=800, 
    title_text="🧗 Analyse Biomécanique - Efficacité de la Grimpe", 
    template="plotly_white",
    hovermode="x unified"
)

# Affichage dans le navigateur web
print("Ouverture du graphique dans le navigateur...")
fig.show()