# 🖐️🎙️ Contrôleur Multimodal de Présentations PowerPoint (Vision + NLP Hors Ligne)

Application Python en temps réel permettant de piloter une présentation **PowerPoint** (ou Google Slides) sans contact, en combinant la **reconnaissance des gestes de la main** par webcam et des **commandes vocales en français 100 % hors ligne** (sans Wi-Fi ni API Cloud).

---

## ✨ Fonctionnalités principales

* **Détection gestuelle en temps réel (30+ FPS) :** Suivi des 21 points clés (*landmarks*) de la main via **MediaPipe Tasks (`HandLandmarker`)** et **OpenCV**.
* **Pipeline NLP 100 % hors ligne :** Transcription vocale locale via **Vosk**, prétraitement textuel (normalisation Unicode NFD sans accents + extraction d'intentions) et confirmation vocale hors ligne via **pyttsx3**.
* **Stabilité anti-rebond :** Validation sur 5 images consécutives et délai de blocage (*cooldown* de 1,5 s) pour éviter les déclenchements accidentels en direct.
* **Incrustation toujours au premier plan :** Fenêtre caméra miniature ancrée en bas à droite par-dessus le mode Diaporama de PowerPoint.

---

## 🎮 Commandes supportées

### 1. Contrôle par gestes de la main
| Geste | Action | Touche simulée |
| :--- | :--- | :---: |
| ☝️ **Index seul levé** | Diapositive suivante | `→` |
| ✌️ **Index + Majeur levés** | Diapositive précédente | `←` |
| ✊ **Poing fermé** | Écran noir / Reprise de la présentation | `B` |
| 🖐️ **Main ouverte (5 doigts)** | Active l'écoute vocale pendant 3 secondes | *Mode NLP* |

### 2. Commandes vocales (après le geste *Main ouverte*)
| Phrase prononcée (mots-clés) | Action dans PowerPoint | Touche simulée |
| :--- | :--- | :---: |
| *"Aller à la fin"*, *"dernière"* | Aller à la dernière diapositive | `End` |
| *"Recommencer"*, *"début"*, *"première"* | Revenir à la première diapositive | `Home` |
| *"Quitter"*, *"sortir"*, *"arrêter"* | Quitter le mode Diaporama | `Esc` |

---

## 🛠️ Stack Technique

* **Vision par Ordinateur :** `OpenCV`, `MediaPipe Tasks` (`HandLandmarker`)
* **NLP & Audio Hors Ligne :** `Vosk` (modèle acoustique français léger), `sounddevice`, `pyttsx3`
* **Automatisation Système :** `PyAutoGUI`

---

## 🚀 Installation et Lancement

### Cloner le dépôt et installer les dépendances
```bash
git clone https://github.com
cd VOTRE_DEPOT
pip install -r requirements.txt