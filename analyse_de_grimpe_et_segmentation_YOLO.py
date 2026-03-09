import cv2
import pandas as pd
import numpy as np
from ultralytics import YOLO

# ==========================================
# PARAMÈTRES UTILISATEUR
# ==========================================
CHEMIN_VIDEO = "../data/Video_ytb_1.mp4" 
FPS_CIBLE = 45  
# ==========================================

# --- 1. CHARGEMENT DES DEUX MODÈLES SUR LE GPU ---
print("Chargement des modèles YOLO (Attention, ça va chauffer la carte graphique !)...")
model_pose = YOLO("yolov8x-pose.pt")  # Pour le squelette
model_seg = YOLO("yolov8x-seg.pt")    # Pour le masque de détourage

cap = cv2.VideoCapture(CHEMIN_VIDEO)
largeur = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
hauteur = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps_original = int(cap.get(cv2.CAP_PROP_FPS))
if fps_original == 0: fps_original = 30 

saut_de_frame = max(1, round(fps_original / FPS_CIBLE))
fps_reel_sortie = fps_original / saut_de_frame

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('resultat_yolo_ultime.mp4', fourcc, fps_reel_sortie, (largeur, hauteur))

trajectoire_bassin = []
historique_donnees = []
frame_index_brut = 0  
frame_index_sauve = 0 

POINTS_INTERET = {
    'Epaule_G': 5, 'Epaule_D': 6, 'Poignet_G': 9, 'Poignet_D': 10,
    'Hanche_G': 11, 'Hanche_D': 12, 'Cheville_G': 15, 'Cheville_D': 16
}

CONNEXIONS_SQUELETTE = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), 
    (5, 11), (6, 12), (11, 12), 
    (11, 13), (13, 15), (12, 14), (14, 16)
]

print("Analyse ultime en cours (Pose + Segmentation)...")
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
        
    if frame_index_brut % saut_de_frame != 0:
        frame_index_brut += 1
        continue
        
    # --- 2. DOUBLE INFÉRENCE IA ---
    # On fait travailler les deux modèles sur la même image
    result_seg = model_seg(frame, verbose=False)[0]
    result_pose = model_pose(frame, verbose=False)[0]
    
    # --- 3. APPLICATION DU DÉTOURAGE (CONTOUR + TRANSPARENCE) ---
    if result_seg.masks is not None:
        masque_brut = result_seg.masks.data[0].cpu().numpy()
        masque_redimensionne = cv2.resize(masque_brut, (largeur, hauteur))
        
        # On convertit le masque en format binaire (0 ou 1) compatible avec OpenCV (uint8)
        masque_2d = (masque_redimensionne > 0.5).astype(np.uint8)
        
        # ÉTAPE A : Le voile semi-transparent (Alpha Blending)
        # On crée un calque de la couleur de notre choix (ex: Violet clair / Magenta)
        calque_couleur = np.zeros_like(frame, dtype=np.uint8)
        calque_couleur[:] = (255, 0, 255) # Couleur BGR
        
        # On découpe ce calque couleur à la forme de ton corps
        silhouette_coloree = cv2.bitwise_and(calque_couleur, calque_couleur, mask=masque_2d)
        
        # On fusionne la silhouette avec l'image d'origine (opacité à 30%)
        # Mathématiquement : frame_finale = (silhouette * 0.3) + (frame * 1.0)
        cv2.addWeighted(silhouette_coloree, 0.3, frame, 1.0, 0, frame)
        
        # ÉTAPE B : Le tracé du contour
        # L'algorithme cherche les bords externes du masque binaire
        contours, _ = cv2.findContours(masque_2d, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # On dessine le contour sur l'image (en violet fluo, épaisseur 2 pixels)
        cv2.drawContours(frame, contours, -1, (255, 0, 255), 2)

    # --- 4. DESSIN DU SQUELETTE ET DES POINTS (POSE) ---
    donnees_frame = {'Frame': frame_index_sauve, 'Temps_sec': round(frame_index_sauve / fps_reel_sortie, 3)}
    
    if result_pose.keypoints is not None and len(result_pose.keypoints.data) > 0:
        keypoints = result_pose.keypoints.data[0].cpu().numpy()
        
        # Dessin des lignes du squelette
        for (idx1, idx2) in CONNEXIONS_SQUELETTE:
            x1, y1, conf1 = keypoints[idx1]
            x2, y2, conf2 = keypoints[idx2]
            if conf1 > 0.5 and conf2 > 0.5:
                cv2.line(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        
        # Dessin des points d'intérêt
        for nom, index in POINTS_INTERET.items():
            cx, cy, confiance = keypoints[index]
            donnees_frame[f'{nom}_X'] = cx
            donnees_frame[f'{nom}_Y'] = cy
            if confiance > 0.6:
                cv2.circle(frame, (int(cx), int(cy)), 6, (0, 255, 255), -1)
                
        # Calcul et dessin du bassin
        hg_x, hg_y, conf_hg = keypoints[11]
        hd_x, hd_y, conf_hd = keypoints[12]
        
        if conf_hg > 0.5 and conf_hd > 0.5:
            bassin_x, bassin_y = (hg_x + hd_x) / 2, (hg_y + hd_y) / 2
            donnees_frame['Bassin_X'] = bassin_x
            donnees_frame['Bassin_Y'] = bassin_y
            
            trajectoire_bassin.append((int(bassin_x), int(bassin_y)))
            for i in range(1, len(trajectoire_bassin)):
                cv2.line(frame, trajectoire_bassin[i-1], trajectoire_bassin[i], (255, 200, 0), 3)
            cv2.circle(frame, (int(bassin_x), int(bassin_y)), 10, (0, 0, 255), -1)
            
    historique_donnees.append(donnees_frame)
    
    cv2.imshow('Grimpe Ultimate - Pose & Mask', frame)
    out.write(frame)
    
    frame_index_brut += 1
    frame_index_sauve += 1
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

df = pd.DataFrame(historique_donnees)
df.to_csv("donnees_grimpe.csv", index=False, sep=';', decimal=',')
print("Terminé ! Vidéo ultime générée.")