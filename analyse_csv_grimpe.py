import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.signal import find_peaks

date_video = "14_03_2026"
niveau_voie = "Green"
prenom = "Adrien"
savedir = f"sauvegarde/{date_video}"

print("Chargement des données de grimpe...")
df = pd.read_csv(f"{savedir}/donnees_grimpe_{date_video}_{niveau_voie}_{prenom}.mp4.csv", sep=';', decimal=',')
df = df.dropna(subset=['Bassin_X', 'Bassin_Y']).reset_index(drop=True)

FPS = 60
FENETRE = 5 

def lisser(serie):
    return serie.rolling(window=FENETRE, center=True).mean().bfill().ffill()

# Calcul du temps (dt)
df['dt'] = df['Temps_sec'].diff().fillna(1/FPS)

# ==========================================
# 2. CALCUL DES KPIs (Mathématiques & Biomécanique)
# ==========================================
print("Calcul de la cinématique et des métriques posturales...")

# --- A. Cinématique du Bassin (Vitesse et Jerk) ---
df['B_X_lisse'] = lisser(df['Bassin_X'])
df['B_Y_lisse'] = lisser(df['Bassin_Y'])

df['Vitesse_B_X'] = df['B_X_lisse'].diff() / df['dt']
df['Vitesse_B_Y'] = df['B_Y_lisse'].diff() / df['dt']
df['Vitesse_Bassin'] = lisser(np.sqrt(df['Vitesse_B_X']**2 + df['Vitesse_B_Y']**2))

df['Accel_Bassin'] = lisser(df['Vitesse_Bassin'].diff() / df['dt'])
df['Jerk_Bassin'] = lisser(df['Accel_Bassin'].diff() / df['dt'])

# --- B. Immobilité (Verrouillage) ---
# On vérifie si les poignets bougent (vitesse < 15 pixels/sec = verrouillage)
df['Vit_Poignet_D'] = lisser(np.sqrt((df['Poignet_D_X'].diff()/df['dt'])**2 + (df['Poignet_D_Y'].diff()/df['dt'])**2))
df['Vit_Poignet_G'] = lisser(np.sqrt((df['Poignet_G_X'].diff()/df['dt'])**2 + (df['Poignet_G_Y'].diff()/df['dt'])**2))

# Statique si au moins un poignet est immobile
df['Est_Statique'] = (df['Vit_Poignet_D'] < 15) | (df['Vit_Poignet_G'] < 15)

# --- C. Trigonométrie : Angle des Coudes ---
def calculer_angle(A_x, A_y, B_x, B_y, C_x, C_y):
    # Angle en B (Coude) formé par A (Epaule) et C (Poignet)
    BA = np.array([A_x - B_x, A_y - B_y])
    BC = np.array([C_x - B_x, C_y - B_y])
    cosine_angle = np.dot(BA, BC) / (np.linalg.norm(BA) * np.linalg.norm(BC) + 1e-6)
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
    return np.degrees(np.arccos(cosine_angle))

angles_g, angles_d = [], []
for i, row in df.iterrows():
    ag = calculer_angle(row['Epaule_G_X'], row['Epaule_G_Y'], row['Coude_G_X'], row['Coude_G_Y'], row['Poignet_G_X'], row['Poignet_G_Y'])
    ad = calculer_angle(row['Epaule_D_X'], row['Epaule_D_Y'], row['Coude_D_X'], row['Coude_D_Y'], row['Poignet_D_X'], row['Poignet_D_Y'])
    angles_g.append(ag)
    angles_d.append(ad)

df['Angle_Coude_G'] = lisser(pd.Series(angles_g))
df['Angle_Coude_D'] = lisser(pd.Series(angles_d))

# --- D. Polygone d'Appui (Déséquilibre) ---
# Le bassin sort-il de la zone délimitée par les pieds et les mains ?
df['Min_X_Appui'] = df[['Poignet_G_X', 'Poignet_D_X', 'Cheville_G_X', 'Cheville_D_X']].min(axis=1)
df['Max_X_Appui'] = df[['Poignet_G_X', 'Poignet_D_X', 'Cheville_G_X', 'Cheville_D_X']].max(axis=1)
df['En_Desequilibre'] = (df['B_X_lisse'] < df['Min_X_Appui']) | (df['B_X_lisse'] > df['Max_X_Appui'])

# ==========================================
# 3. IDENTIFICATION DES ERREURS (Highlights)
# ==========================================
erreurs = []

# Erreur 1 : Mouvements saccadés (Pics de Jerk extrêmes)
seuil_jerk = df['Jerk_Bassin'].mean() + 2 * df['Jerk_Bassin'].std()
pics_jerk, _ = find_peaks(df['Jerk_Bassin'], height=seuil_jerk, distance=FPS)
for p in pics_jerk:
    erreurs.append({'Temps': df.loc[p, 'Temps_sec'], 'Type': 'Mouvement saccadé (Jerk)', 'Valeur': df.loc[p, 'Jerk_Bassin']})

# Erreur 2 : Bras pliés pendant le repos (Tension inutile)
# Statique + Angle < 120° (Bras fort plié)
masque_tension = df['Est_Statique'] & ((df['Angle_Coude_G'] < 120) | (df['Angle_Coude_D'] < 120))
# On isole les moments où ça arrive pour ne pas spammer
df['Changement_Tension'] = masque_tension.astype(int).diff()
debuts_tension = df[df['Changement_Tension'] == 1].index
for t in debuts_tension:
    erreurs.append({'Temps': df.loc[t, 'Temps_sec'], 'Type': 'Repos bras pliés (Tension)', 'Valeur': min(df.loc[t, 'Angle_Coude_G'], df.loc[t, 'Angle_Coude_D'])})

# ==========================================
# 4. LE SCORE GLOBAL (SUR 100)
# ==========================================
# Poids du score : 40% Fluidité, 30% Rythme, 30% Posture
temps_total = df['Temps_sec'].max()
ratio_statique = df['Est_Statique'].sum() / len(df)
score_rythme = max(0, 30 - (ratio_statique * 50)) # Tombe à 0 si > 60% statique

jerk_moyen = df['Jerk_Bassin'].abs().mean()
score_fluidite = max(0, 40 - (jerk_moyen / 100)) # Pénalité basée sur les à-coups

ratio_desequilibre = df['En_Desequilibre'].sum() / len(df)
score_posture = max(0, 30 - (ratio_desequilibre * 100))

score_total = round(score_rythme + score_fluidite + score_posture)

print("\n" + "="*40)
print(f"🏆 SCORE DE GRIMPE : {score_total} / 100")
print(f"   - Rythme : {round(score_rythme)}/30")
print(f"   - Fluidité : {round(score_fluidite)}/40")
print(f"   - Posture : {round(score_posture)}/30")
print("="*40)
print("\n🚨 RAPPORTS D'ERREURS DÉTECTÉES :")
for err in sorted(erreurs, key=lambda x: x['Temps']):
    print(f" ⏱️ {err['Temps']:.2f}s -> {err['Type']}")

# ==========================================
# 5. GÉNÉRATION DU DASHBOARD PLOTLY
# ==========================================
print("\nGénération du Dashboard visuel...")

fig = make_subplots(
    rows=2, cols=2,
    subplot_titles=(
        "1. Trajectoire du Bassin (Vue murale)", 
        "2. Vitesse et Jerk (Mouvements saccadés)",
        "3. Angle des Coudes (Tension bras)",
        "4. Analyse du Verrouillage"
    ),
    vertical_spacing=0.1, horizontal_spacing=0.08,
    specs=[[{"rowspan": 2}, {}], [None, {}]] # Le graphique 1 prend toute la hauteur à gauche
)

# --- Graph 1 : Trajectoire ---
fig.add_trace(go.Scatter(
    x=df['B_X_lisse'], y=df['B_Y_lisse'], mode='lines+markers',
    marker=dict(color=df['Temps_sec'], colorscale='Viridis', showscale=True, size=4),
    name='Bassin'
), row=1, col=1)
fig.update_yaxes(autorange="reversed", row=1, col=1) # Y inversé pour coller à la vidéo

# --- Graph 2 : Vitesse & Jerk ---
fig.add_trace(go.Scatter(x=df['Temps_sec'], y=df['Vitesse_Bassin'], mode='lines', name='Vitesse (px/s)', line=dict(color='blue')), row=1, col=2)
# Marqueurs pour les pics de jerk (erreurs)
for err in erreurs:
    if "Jerk" in err['Type']:
        fig.add_vline(x=err['Temps'], line_width=2, line_dash="dash", line_color="red", row=1, col=2, annotation_text="Choc")

# --- Graph 3 : Angle des Coudes ---
fig.add_trace(go.Scatter(x=df['Temps_sec'], y=df['Angle_Coude_G'], mode='lines', name='Coude Gauche (°)', line=dict(color='orange')), row=2, col=2)
fig.add_trace(go.Scatter(x=df['Temps_sec'], y=df['Angle_Coude_D'], mode='lines', name='Coude Droit (°)', line=dict(color='green')), row=2, col=2)
# Ligne idéale de repos (180°) et zone critique
fig.add_hline(y=120, line_dash="dot", line_color="red", annotation_text="Zone bras pliés (Épuisement)", row=2, col=2)

fig.update_layout(height=800, title_text=f"🧗 Dashboard d'Analyse Biomécanique | SCORE : {score_total}/100", template="plotly_white")
fig.show()