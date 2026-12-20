"""
=====================================================================
 Contrôle de PowerPoint par gestes de la main - VERSION 2 (Vision + NLP)
 Compatible MediaPipe >= 0.10.30 / 1.x (API Tasks HandLandmarker)
=====================================================================
 Gestes :
   - Index seul levé         -> diapositive suivante   (touche ->)
   - Index + majeur levés    -> diapositive précédente (touche <-)
   - Poing fermé             -> écran noir / reprise    (touche B)
   - Main ouverte (5 doigts) -> écoute vocale pendant 3 secondes

 Commandes vocales (français) :
   - "Aller à la fin" / "dernière"      -> touche Fin   (end)
   - "Recommencer" / "début"            -> touche Début (home)
   - "Quitter" / "sortir" / "arrêter"   -> touche Échap (esc)
 Le programme confirme chaque action à voix haute.
 Reconnaissance vocale 100 % HORS LIGNE : sounddevice (micro) + Vosk
 (modèle français téléchargé une seule fois, ~41 Mo).

 Utilisation : lancer le diaporama (F5), lancer le script, puis
 CLIQUER UNE FOIS sur le diaporama pour lui redonner le focus.
=====================================================================
"""

import json
import os
import platform
import time
import unicodedata
import urllib.request
import zipfile

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pyautogui
import pyttsx3              # synthèse vocale (hors ligne)
import sounddevice as sd    # enregistrement du micro
import vosk                 # reconnaissance vocale hors ligne


# ---------------------------------------------------------------
# 1. PARAMÈTRES
# ---------------------------------------------------------------
INDEX_CAMERA = 0
LARGEUR_CAPTURE = 640
HAUTEUR_CAPTURE = 480

NOM_FENETRE = "Controle gestuel - V2"
LARGEUR_FENETRE = 320
HAUTEUR_FENETRE = 240

COOLDOWN_SECONDES = 1.5
FRAMES_CONFIRMATION = 5
DUREE_AFFICHAGE_MESSAGE = 2.0

# Gestes répétables en gardant la main levée. Le poing (B, interrupteur)
# et la main ouverte (écoute) ne se déclenchent qu'une fois par apparition.
GESTES_REPETABLES = ("SUIVANT", "PRECEDENT")
pyautogui.FAILSAFE = True

# Modèle officiel Google MediaPipe Hand Landmarker (adresse complète du fichier)
FICHIER_MODELE = "hand_landmarker.task"
URL_MODELE = ("https://storage.googleapis.com/mediapipe-models/"
              "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")

# Paramètres vocaux
DUREE_ECOUTE_SECONDES = 3       # durée de l'enregistrement
FREQUENCE_ECHANTILLONNAGE = 16000  # 16 kHz : fréquence attendue par les modèles Vosk

# Petit modèle Vosk français (~41 Mo), téléchargé puis décompressé la 1re fois
DOSSIER_VOSK = "vosk-model-small-fr-0.22"
URL_VOSK = "https://alphacephei.com/vosk/models/vosk-model-small-fr-0.22.zip"

# Grammaire : la liste FERMÉE des mots que Vosk a le droit de reconnaître.
# Avec seulement ces mots possibles, le petit modèle se trompe beaucoup moins.
# "[unk]" (unknown) absorbe tous les autres sons/mots prononcés.
GRAMMAIRE = ["aller", "à", "la", "au", "fin", "dernière", "recommencer",
             "début", "commencer", "première", "quitter", "sortir",
             "arrêter", "terminer", "[unk]"]

# Dictionnaire d'intentions : mots-clés -> (touche PowerPoint, phrase de confirmation).
# Les mots-clés sont écrits SANS accents car le texte reconnu est normalisé.
INTENTIONS = {
    "QUITTER": (["quitter", "sortir", "arreter", "terminer", "stop"],
                "esc", "Je quitte le diaporama"),
    "FIN": (["fin", "derniere", "dernier"],
            "end", "Je vais a la derniere diapositive"),
    "DEBUT": (["recommencer", "debut", "premiere", "commencer"],
              "home", "Je reviens au debut"),
}

# Numéros des points MediaPipe (21 landmarks)
BOUTS_DES_DOIGTS = [8, 12, 16, 20]
ARTICULATIONS_PIP = [6, 10, 14, 18]
BOUT_POUCE = 4
ARTICULATION_POUCE = 3
BASE_AURICULAIRE = 17

# Connexions des os de la main pour le dessin OpenCV
CONNEXIONS_MAIN = [
    (0, 1), (1, 2), (2, 3), (3, 4),                   # Pouce
    (0, 5), (5, 6), (6, 7), (7, 8),                   # Index
    (5, 9), (9, 10), (10, 11), (11, 12),              # Majeur
    (9, 13), (13, 14), (14, 15), (15, 16),            # Annulaire
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # Auriculaire + paume
]


# ---------------------------------------------------------------
# 2. TÉLÉCHARGEMENT DU MODÈLE (SI ABSENT)
# ---------------------------------------------------------------
def verifier_modele():
    """Télécharge hand_landmarker.task la première fois (environ 7 Mo)."""
    if not os.path.exists(FICHIER_MODELE):
        print("Téléchargement du modèle MediaPipe HandLandmarker en cours...")
        urllib.request.urlretrieve(URL_MODELE, FICHIER_MODELE)
        print("Téléchargement terminé !")


# ---------------------------------------------------------------
# 3. FONCTIONS DE VISION (inchangées depuis la V1)
# ---------------------------------------------------------------
def distance(point_a, point_b):
    """Distance euclidienne 2D entre deux landmarks normalisés."""
    return ((point_a.x - point_b.x) ** 2 + (point_a.y - point_b.y) ** 2) ** 0.5


def doigts_leves(points):
    """
    Renvoie [pouce, index, majeur, annulaire, auriculaire] -> True si levé.
    y augmente vers le BAS : bout.y < articulation.y  =>  doigt levé.
    Pouce : il se replie sur le côté, on compare donc des distances
    à la base de l'auriculaire (point 17).
    """
    pouce = (distance(points[BOUT_POUCE], points[BASE_AURICULAIRE])
             > distance(points[ARTICULATION_POUCE], points[BASE_AURICULAIRE]))

    autres_doigts = []
    for bout, articulation in zip(BOUTS_DES_DOIGTS, ARTICULATIONS_PIP):
        autres_doigts.append(points[bout].y < points[articulation].y)

    return [pouce] + autres_doigts


def detecter_geste(doigts):
    """Traduit les doigts levés en nom de geste."""
    pouce, index, majeur, annulaire, auriculaire = doigts

    if pouce and index and majeur and annulaire and auriculaire:
        return "MAIN_OUVERTE"
    if index and not majeur and not annulaire and not auriculaire:
        return "SUIVANT"
    if index and majeur and not annulaire and not auriculaire:
        return "PRECEDENT"
    if not index and not majeur and not annulaire and not auriculaire:
        return "PAUSE"
    return "AUCUN"


def dessiner_main(image, landmarks):
    """Dessine les 21 articulations et les os de la main avec OpenCV."""
    h, w, _ = image.shape
    # Coordonnées normalisées (0-1) -> pixels : on multiplie par la taille de l'image
    coordonnees_pixels = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

    for debut, fin in CONNEXIONS_MAIN:
        cv2.line(image, coordonnees_pixels[debut], coordonnees_pixels[fin], (0, 255, 0), 2)
    for px, py in coordonnees_pixels:
        cv2.circle(image, (px, py), 4, (0, 0, 255), -1)


# ---------------------------------------------------------------
# 4. FONCTIONS NLP (nouveau en V2)
# ---------------------------------------------------------------
def verifier_modele_vosk():
    """Télécharge et décompresse le modèle Vosk français s'il est absent."""
    if not os.path.isdir(DOSSIER_VOSK):
        print("Téléchargement du modèle vocal Vosk (une seule fois, ~41 Mo)...")
        fichier_zip = DOSSIER_VOSK + ".zip"
        urllib.request.urlretrieve(URL_VOSK, fichier_zip)
        with zipfile.ZipFile(fichier_zip) as archive:
            archive.extractall(".")      # crée le dossier vosk-model-small-fr-0.22
        os.remove(fichier_zip)
        print("Modèle vocal prêt !")


def initialiser_vosk():
    """
    Charge le modèle Vosk en mémoire UNE SEULE FOIS au démarrage
    (quelques secondes), au lieu de le recharger à chaque écoute.
    Renvoie None si le modèle ou le micro pose problème :
    le mode gestes reste alors utilisable.
    """
    try:
        verifier_modele_vosk()
        vosk.SetLogLevel(-1)             # masque les messages techniques de Vosk
        modele = vosk.Model(DOSSIER_VOSK)
        sd.check_input_settings(samplerate=FREQUENCE_ECHANTILLONNAGE, channels=1)
        return modele
    except Exception as erreur:
        print(f"Mode vocal désactivé : {erreur}")
        return None


def parler(texte):
    """
    Confirmation vocale avec pyttsx3 (fonctionne hors ligne, via SAPI5 sous Windows).
    On recrée le moteur à chaque appel : sous Windows, réutiliser le même
    moteur bloque parfois au deuxième runAndWait().
    """
    moteur = pyttsx3.init()
    for voix in moteur.getProperty("voices"):
        # On choisit une voix française si Windows en a une (ex. Hortense)
        if "FR-FR" in voix.id.upper() or "FRENCH" in voix.name.upper():
            moteur.setProperty("voice", voix.id)
            break
    moteur.setProperty("rate", 170)   # vitesse de parole (mots/minute)
    moteur.say(texte)
    moteur.runAndWait()               # bloque jusqu'à la fin de la phrase
    moteur.stop()


def ecouter_commande_vocale(modele):
    """
    1. sounddevice enregistre 3 s de son : 16 000 échantillons/seconde,
       1 canal (mono), entiers 16 bits (int16) = format attendu par Vosk.
    2. Vosk transforme ce son en texte, localement (aucune connexion).
    Renvoie le texte reconnu ("" si rien de compris).
    """
    try:
        nb_echantillons = int(DUREE_ECOUTE_SECONDES * FREQUENCE_ECHANTILLONNAGE)
        audio = sd.rec(nb_echantillons, samplerate=FREQUENCE_ECHANTILLONNAGE,
                       channels=1, dtype="int16")
        sd.wait()                        # attend la fin des 3 secondes
    except sd.PortAudioError as erreur:  # micro débranché / occupé
        print(f"Erreur micro : {erreur}")
        return ""

    # Un reconnaisseur neuf à chaque écoute, limité à notre grammaire
    reconnaisseur = vosk.KaldiRecognizer(modele, FREQUENCE_ECHANTILLONNAGE,
                                         json.dumps(GRAMMAIRE))
    reconnaisseur.AcceptWaveform(audio.tobytes())   # numpy -> octets bruts
    resultat = json.loads(reconnaisseur.FinalResult())  # ex. {"text": "aller à la fin"}

    texte = resultat.get("text", "").replace("[unk]", "").strip()
    print(f"Texte reconnu : '{texte}'")
    return texte


def normaliser(texte):
    """
    Met en minuscules et retire les accents : "Dernière" -> "derniere".
    Ainsi un seul mot-clé suffit, quelle que soit la façon dont Google écrit le mot.
    """
    texte = texte.lower()
    texte = unicodedata.normalize("NFD", texte)       # "è" -> "e" + accent séparé
    return "".join(c for c in texte if unicodedata.category(c) != "Mn")  # supprime les accents


def analyser_intention(texte):
    """
    Analyse par mots-clés : on découpe la phrase en mots et on cherche
    si l'un d'eux appartient à la liste d'une intention.
    On compare des MOTS entiers (et pas des sous-chaînes) pour que "fin"
    ne soit pas trouvé dans "enfin".
    Renvoie le nom de l'intention ou None.
    """
    mots = normaliser(texte).replace("'", " ").split()
    for intention, (mots_cles, _touche, _phrase) in INTENTIONS.items():
        for mot in mots:
            if mot in mots_cles:
                return intention
    return None


def executer_commande_vocale(modele_vocal):
    """Enchaîne : écoute -> analyse d'intention -> touche PowerPoint -> confirmation vocale."""
    if modele_vocal is None:
        return "Mode vocal indisponible"

    texte = ecouter_commande_vocale(modele_vocal)
    if not texte:
        parler("Je n'ai pas compris")
        return "Commande non comprise"

    intention = analyser_intention(texte)
    if intention is None:
        parler("Commande inconnue")
        return f"Inconnu : {texte}"

    _mots_cles, touche, phrase = INTENTIONS[intention]
    pyautogui.press(touche)   # d'abord l'action, puis la confirmation
    parler(phrase)
    return f"Vocal : {intention}"


# ---------------------------------------------------------------
# 5. FONCTION D'ACTION POWERPOINT
# ---------------------------------------------------------------
def executer_action(geste, modele_vocal):
    """Envoie la touche clavier correspondant au geste (ou lance l'écoute vocale)."""
    if geste == "SUIVANT":
        pyautogui.press("right")
        return "Diapositive suivante"
    if geste == "PRECEDENT":
        pyautogui.press("left")
        return "Diapositive precedente"
    if geste == "PAUSE":
        pyautogui.press("b")
        return "Ecran noir / reprise"
    if geste == "MAIN_OUVERTE":
        return executer_commande_vocale(modele_vocal)
    return ""


# ---------------------------------------------------------------
# 6. AFFICHAGE
# ---------------------------------------------------------------
def configurer_fenetre():
    """Petite fenêtre toujours au premier plan en bas à droite."""
    cv2.namedWindow(NOM_FENETRE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(NOM_FENETRE, LARGEUR_FENETRE, HAUTEUR_FENETRE)

    largeur_ecran, hauteur_ecran = pyautogui.size()
    cv2.moveWindow(NOM_FENETRE,
                   largeur_ecran - LARGEUR_FENETRE - 20,
                   hauteur_ecran - HAUTEUR_FENETRE - 80)

    cv2.setWindowProperty(NOM_FENETRE, cv2.WND_PROP_TOPMOST, 1)


def afficher_infos(image, geste, message, fps, temps_restant):
    """Affiche le statut en direct sur l'image."""
    cv2.putText(image, f"Geste : {geste}", (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    cv2.putText(image, f"FPS : {int(fps)}", (10, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    if temps_restant > 0:
        cv2.putText(image, f"Cooldown : {temps_restant:.1f}s", (10, 115),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
    if message:
        cv2.putText(image, message, (10, image.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)


def afficher_ecoute(image):
    """
    Affiche "ECOUTE..." AVANT de lancer l'écoute. L'écoute est bloquante
    (la vidéo se fige ~3 s), donc on montre l'image tout de suite avec
    imshow + waitKey(1) pour que le public voie que le micro est actif.
    """
    cv2.rectangle(image, (0, 0), (image.shape[1], 60), (0, 0, 0), -1)
    cv2.putText(image, "ECOUTE... parlez", (10, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
    cv2.imshow(NOM_FENETRE, image)
    cv2.waitKey(1)


# ---------------------------------------------------------------
# 7. BOUCLE PRINCIPALE
# ---------------------------------------------------------------
def main():
    verifier_modele()
    modele_vocal = initialiser_vosk()

    # Détecteur MediaPipe Tasks en mode VIDEO : il exploite la continuité
    # entre images (suivi) au lieu de redétecter la main à chaque image.
    base_options = python.BaseOptions(model_asset_path=FICHIER_MODELE)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.7,
        min_tracking_confidence=0.7,
    )

    if platform.system() == "Windows":
        camera = cv2.VideoCapture(INDEX_CAMERA, cv2.CAP_DSHOW)
    else:
        camera = cv2.VideoCapture(INDEX_CAMERA)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, LARGEUR_CAPTURE)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, HAUTEUR_CAPTURE)

    if not camera.isOpened():
        print("Erreur : impossible d'ouvrir la webcam.")
        return

    configurer_fenetre()

    geste_candidat = "AUCUN"
    compteur_stabilite = 0
    dernier_geste_execute = "AUCUN"
    temps_derniere_action = 0.0
    message_actif = ""
    temps_message = 0.0
    temps_frame_precedent = time.time()
    debut_programme = time.time()

    with vision.HandLandmarker.create_from_options(options) as detecteur:
        while True:
            succes, image = camera.read()
            if not succes:
                break

            image = cv2.flip(image, 1)
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # Format mp.Image + timestamp en ms (obligatoire et croissant en mode VIDEO)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
            timestamp_ms = int((time.time() - debut_programme) * 1000)
            resultat = detecteur.detect_for_video(mp_image, timestamp_ms)

            geste_detecte = "AUCUN"
            if resultat.hand_landmarks:
                landmarks_main = resultat.hand_landmarks[0]
                dessiner_main(image, landmarks_main)
                geste_detecte = detecter_geste(doigts_leves(landmarks_main))

            # --- Stabilité : un geste (y compris "AUCUN") doit durer plusieurs images ---
            if geste_detecte == geste_candidat:
                compteur_stabilite += 1
            else:
                geste_candidat = geste_detecte
                compteur_stabilite = 1
            geste_confirme = compteur_stabilite >= FRAMES_CONFIRMATION

            # On "réarme" le poing et la main ouverte seulement quand l'absence
            # de geste est CONFIRMÉE (et pas sur une seule image ratée).
            if geste_confirme and geste_candidat == "AUCUN":
                dernier_geste_execute = "AUCUN"

            # --- Cooldown et déclenchement ---
            maintenant = time.time()
            temps_restant = max(0.0, COOLDOWN_SECONDES - (maintenant - temps_derniere_action))

            if geste_confirme and geste_candidat != "AUCUN" and temps_restant == 0:
                peut_executer = (geste_candidat != dernier_geste_execute
                                 or geste_candidat in GESTES_REPETABLES)
                if peut_executer:
                    if geste_candidat == "MAIN_OUVERTE":
                        afficher_ecoute(image)
                    message_actif = executer_action(geste_candidat, modele_vocal)
                    # time.time() APRÈS l'action : pour l'écoute vocale (plusieurs
                    # secondes), le cooldown démarre à la fin et non au début.
                    temps_derniere_action = time.time()
                    temps_message = temps_derniere_action
                    dernier_geste_execute = geste_candidat
                    compteur_stabilite = 0

            if maintenant - temps_message > DUREE_AFFICHAGE_MESSAGE:
                message_actif = ""

            fps = 1.0 / max(maintenant - temps_frame_precedent, 1e-5)
            temps_frame_precedent = maintenant

            afficher_infos(image, geste_detecte, message_actif, fps, temps_restant)
            cv2.imshow(NOM_FENETRE, image)

            touche = cv2.waitKey(1) & 0xFF
            if touche == ord("q") or touche == 27:
                break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()