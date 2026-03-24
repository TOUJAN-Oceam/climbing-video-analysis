import os
import cv2
import pandas as pd
import numpy as np
from ultralytics import YOLO


date_video = "14_03_2026"
niveau_voie = "Green"
prenom = "Adrien"
extension = ".mp4"

Nom_fichier = f"{date_video}_{niveau_voie}_{prenom}" + extension
CHEMIN_VIDEO = "../data/" + Nom_fichier

# Création dynamique du chemin de sauvegarde
dossier_sauvegarde = f"sauvegarde/{date_video}"
os.makedirs(dossier_sauvegarde, exist_ok=True) # Crée le dossier s'il n'existe pas

chemin_video_sortie = os.path.join(dossier_sauvegarde, f"video_{Nom_fichier}")
chemin_csv_sortie = os.path.join(dossier_sauvegarde, f"donnees_grimpe_{date_video}_{niveau_voie}_{prenom}.csv")

FPS_CIBLE = 60  
# ==========================================

print("Chargement des modèles YOLO (Attention, ça va chauffer la carte graphique !)...")
model_pose = YOLO("yolov8x-pose.pt")  
model_pose = YOLO("yolo11x-pose.pt")

model_seg = YOLO("yolov8x-seg.pt")    


cap = cv2.VideoCapture(CHEMIN_VIDEO)
largeur = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
hauteur = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps_original = int(cap.get(cv2.CAP_PROP_FPS))
if fps_original == 0: fps_original = 30 

saut_de_frame = max(1, round(fps_original / FPS_CIBLE))
fps_reel_sortie = fps_original / saut_de_frame

# On utilise le bon chemin pour sauvegarder la vidéo
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(chemin_video_sortie, fourcc, fps_reel_sortie, (largeur, hauteur))

trajectoire_bassin = []
historique_donnees = []
frame_index_brut = 0  
frame_index_sauve = 0 

POINTS_INTERET = {
    'Nez': 0, 
    'Epaule_G': 5, 'Epaule_D': 6, 'Coude_G': 7, 'Coude_D': 8,
    'Poignet_G': 9, 'Poignet_D': 10,
    'Hanche_G': 11, 'Hanche_D': 12, 'Genou_G': 13, 'Genou_D': 14,
    'Cheville_G': 15, 'Cheville_D': 16
}

CONNEXIONS_SQUELETTE = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), 
    (5, 11), (6, 12), (11, 12), 
    (11, 13), (13, 15), (12, 14), (14, 16)
]

print("Analyse ultime en cours (Extraction des données silencieuse)...")
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
        
    if frame_index_brut % saut_de_frame != 0:
        frame_index_brut += 1
        continue
        
    # --- 2. DOUBLE INFÉRENCE IA ---
    result_seg = model_seg(frame, verbose=False)[0]
    result_pose = model_pose(frame, imgsz=1280, verbose=False)[0]
    
    # --- INITIALISATION DES DONNÉES DE LA FRAME ---
    donnees_frame = {
        'Frame': frame_index_sauve, 
        'Temps_sec': round(frame_index_sauve / fps_reel_sortie, 3),
        'Surface_Corps': 0  
    }

    # --- 3. GESTION DE LA SEGMENTATION (Data uniquement, pas de dessin) ---
    if result_seg.masks is not None:
        masque_brut = result_seg.masks.data[0].cpu().numpy()
        masque_redimensionne = cv2.resize(masque_brut, (largeur, hauteur))
        masque_2d = (masque_redimensionne > 0.5).astype(np.uint8)
        
        # On calcule la surface pour le CSV, mais on ne dessine plus le masque rose !
        donnees_frame['Surface_Corps'] = np.sum(masque_2d)

    # --- 4. DESSIN DU SQUELETTE ET EXTRACTION COMPLÈTE ---
    if result_pose.keypoints is not None and len(result_pose.keypoints.data) > 0:
        keypoints = result_pose.keypoints.data[0].cpu().numpy()
        
        for (idx1, idx2) in CONNEXIONS_SQUELETTE:
            x1, y1, conf1 = keypoints[idx1]
            x2, y2, conf2 = keypoints[idx2]
            if conf1 > 0.5 and conf2 > 0.5:
                cv2.line(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        
        for nom, index in POINTS_INTERET.items():
            cx, cy, confiance = keypoints[index]
            donnees_frame[f'{nom}_X'] = cx
            donnees_frame[f'{nom}_Y'] = cy
            donnees_frame[f'{nom}_Confiance'] = confiance 
            
            if confiance > 0.6:
                cv2.circle(frame, (int(cx), int(cy)), 6, (0, 255, 255), -1)
                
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
    
    cv2.imshow('Grimpe Ultimate - Pose Uniquement', frame)
    out.write(frame)
    
    frame_index_brut += 1
    frame_index_sauve += 1
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

# Sauvegarde propre du CSV
df = pd.DataFrame(historique_donnees)
df.to_csv(chemin_csv_sortie, index=False, sep=';', decimal=',')

print("\n" + "="*40)
print(f"Terminé ! Tes fichiers sont prêts dans le dossier : {dossier_sauvegarde}")
print(f"  - Vidéo : video_{date_video}_{niveau_voie}_{prenom}.mp4")
print(f"  - CSV   : donnees_grimpe_{date_video}_{niveau_voie}_{prenom}.csv")
print("="*40)