import cv2
import pandas as pd
from ultralytics import YOLO

# ==========================================
# PARAMÈTRES UTILISATEUR
# ==========================================
CHEMIN_VIDEO = "../data/Video_ytb_1.mp4" 
FPS_CIBLE = 45  # Nombre d'images à analyser par seconde (10 à 15 est idéal en biomécanique)
# ==========================================

print("Chargement de YOLOv8 Pose...")
model = YOLO("yolov8x-pose.pt")

cap = cv2.VideoCapture(CHEMIN_VIDEO)
largeur = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
hauteur = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps_original = int(cap.get(cv2.CAP_PROP_FPS))
if fps_original == 0: fps_original = 30 

# Calcul du saut de frame
saut_de_frame = max(1, round(fps_original / FPS_CIBLE))
fps_reel_sortie = fps_original / saut_de_frame

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('resultat_yolo_squelette.mp4', fourcc, fps_reel_sortie, (largeur, hauteur))

trajectoire_bassin = []
historique_donnees = []
frame_index_brut = 0  # Compteur du fichier vidéo d'origine
frame_index_sauve = 0 # Compteur des frames réellement analysées

POINTS_INTERET = {
    'Epaule_G': 5, 'Epaule_D': 6, 'Poignet_G': 9, 'Poignet_D': 10,
    'Hanche_G': 11, 'Hanche_D': 12, 'Cheville_G': 15, 'Cheville_D': 16
}

# NOUVEAU : Les paires de points à relier pour dessiner le squelette (Format COCO)
CONNEXIONS_SQUELETTE = [
    (5, 6),   # Epaules
    (5, 7), (7, 9),   # Bras Gauche (Epaule -> Coude -> Poignet)
    (6, 8), (8, 10),  # Bras Droit
    (5, 11), (6, 12), # Tronc (Epaules -> Hanches)
    (11, 12), # Bassin
    (11, 13), (13, 15), # Jambe Gauche (Hanche -> Genou -> Cheville)
    (12, 14), (14, 16)  # Jambe Droite
]

print(f"La vidéo d'origine est à {fps_original} FPS.")
print(f"Analyse réduite à environ {fps_reel_sortie} FPS (1 frame sur {saut_de_frame} sera traitée).")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
        
    # --- NOUVEAU : FRAME SKIPPING ---
    # Si la frame actuelle ne correspond pas à notre multiple, on la passe !
    if frame_index_brut % saut_de_frame != 0:
        frame_index_brut += 1
        continue
        
    results = model(frame, verbose=False)
    result = results[0]
    
    donnees_frame = {'Frame': frame_index_sauve, 'Temps_sec': round(frame_index_sauve / fps_reel_sortie, 3)}
    
    if result.keypoints is not None and len(result.keypoints.data) > 0:
        keypoints = result.keypoints.data[0].cpu().numpy()
        
        # --- NOUVEAU : DESSIN DU SQUELETTE ---
        for (idx1, idx2) in CONNEXIONS_SQUELETTE:
            x1, y1, conf1 = keypoints[idx1]
            x2, y2, conf2 = keypoints[idx2]
            
            # On trace la ligne uniquement si l'IA est assez sûre des deux points
            if conf1 > 0.5 and conf2 > 0.5:
                cv2.line(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2) # Lignes vertes
        
        # --- EXTRACTION ET DESSIN DES POINTS ---
        for nom, index in POINTS_INTERET.items():
            cx, cy, confiance = keypoints[index]
            donnees_frame[f'{nom}_X'] = cx
            donnees_frame[f'{nom}_Y'] = cy
            donnees_frame[f'{nom}_Confiance'] = confiance
            
            if confiance > 0.6:
                cv2.circle(frame, (int(cx), int(cy)), 6, (0, 255, 255), -1) # Points jaunes
                
        # --- CALCUL DU BASSIN (CoM) ---
        hg_x, hg_y, conf_hg = keypoints[11]
        hd_x, hd_y, conf_hd = keypoints[12]
        
        if conf_hg > 0.5 and conf_hd > 0.5:
            bassin_x = (hg_x + hd_x) / 2
            bassin_y = (hg_y + hd_y) / 2
            donnees_frame['Bassin_X'] = bassin_x
            donnees_frame['Bassin_Y'] = bassin_y
            
            trajectoire_bassin.append((int(bassin_x), int(bassin_y)))
            
            for i in range(1, len(trajectoire_bassin)):
                cv2.line(frame, trajectoire_bassin[i-1], trajectoire_bassin[i], (255, 200, 0), 3)
            cv2.circle(frame, (int(bassin_x), int(bassin_y)), 10, (0, 0, 255), -1)
            
    historique_donnees.append(donnees_frame)
    
    cv2.imshow('Analyse YOLOv8 avec Squelette', frame)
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
print("Terminé ! Vidéo et CSV générés.")