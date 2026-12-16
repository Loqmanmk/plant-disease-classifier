# Évaluation sur photos réelles

Le modèle atteint 97,4 % d'exactitude sur le test PlantVillage. Ces images sont
prises en laboratoire : une feuille, fond uni, lumière contrôlée. Cette
évaluation mesure ce que vaut le même modèle sur des photos prises au champ.

## Jeu de données : PlantDoc

[PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) (Singh et al.,
CoDS-COMAD 2020, licence CC BY 4.0) contient 2 581 photos réelles, récupérées sur
le web et annotées à la main : fonds encombrés, plusieurs feuilles par image,
lumière naturelle, résolutions variées. C'est le jeu de référence pour tester un
modèle PlantVillage hors du labo, et ses noms de classes suivent ceux de
PlantVillage.

Autres jeux regardés et écartés : Plant Pathology 2020/2021 (pommier
uniquement) et Cassava Leaf Disease (manioc uniquement) ne couvrent aucune de
nos 15 classes.

Le modèle n'a jamais vu PlantDoc, donc ses dossiers `train/` et `test/` servent
tous les deux à l'évaluation. Les fichiers identiques (12 doublons exacts) ne
sont comptés qu'une fois.

### Correspondance des classes

13 de nos 15 classes ont des photos dans PlantDoc, soit 1 092 images uniques.
La correspondance est dans `configs/config.yaml` (`field_eval.mapping`).

| Classe du modèle | Dossier PlantDoc | Images |
|---|---|---|
| Tomato_Bacterial_spot | Tomato leaf bacterial spot | 110 |
| Tomato_Early_blight | Tomato Early blight leaf | 88 |
| Tomato_Late_blight | Tomato leaf late blight | 111 |
| Tomato_Leaf_Mold | Tomato mold leaf | 91 |
| Tomato_Septoria_leaf_spot | Tomato Septoria leaf spot | 149 |
| Tomato_Spider_mites | Tomato two spotted spider mites leaf | 2 |
| Tomato_Target_Spot | aucun | 0 |
| Tomato_Mosaic_virus | Tomato leaf mosaic virus | 54 |
| Tomato_YellowLeaf_Curl | Tomato leaf yellow virus | 75 |
| Tomato_healthy | Tomato leaf | 63 |
| Potato_Early_blight | Potato leaf early blight | 117 |
| Potato_Late_blight | Potato leaf late blight | 100 |
| Potato_healthy | aucun | 0 |
| Pepper_Bacterial_spot | Bell_pepper leaf spot | 71 |
| Pepper_healthy | Bell_pepper leaf | 61 |

Limites de la correspondance :

- **Tomato_Target_Spot** et **Potato_healthy** ne sont pas évaluées.
- **Tomato_Spider_mites** n'a que 2 photos : son score n'a pas de valeur
  statistique.
- « Tomato leaf yellow virus » est rangé avec Tomato_YellowLeaf_Curl, le virus
  jaune le plus courant chez la tomate, mais PlantDoc ne précise pas le virus.
- Le modèle peut toujours prédire les 15 classes. Une prédiction vers une
  classe absente de PlantDoc compte comme une erreur.

## Lancer l'évaluation

Dans Colab, ouvrir `notebooks/field_eval_colab.ipynb` et tout exécuter. Le
notebook monte le Drive, récupère `best.keras`, télécharge PlantDoc, lance
l'évaluation avec et sans TTA, puis copie les résultats dans
`MyDrive/plantdisease_run/field_results/`.

En local :

```bash
git clone --depth 1 https://github.com/pratikkayal/PlantDoc-Dataset data/plantdoc
python -m plantdisease.field_eval --out docs/results/field
python -m plantdisease.field_eval --out docs/results/field_tta --tta --no-gradcam
```

Le script produit, dans le dossier de sortie :

- `RESULTS.md` : tableau PlantVillage contre PlantDoc, rappel par classe,
  confusions les plus fréquentes ;
- `metrics.json` et `classification_report.txt` ;
- `confusion_matrix.png` : lignes = classes PlantDoc, colonnes = les 15
  classes du modèle ;
- `gradcam_errors.png` : les 15 erreurs les plus confiantes, avec la zone
  regardée par le modèle ;
- `predictions.csv` : la prédiction et la confiance pour chaque photo.

Mesures ajoutées par rapport à l'évaluation PlantVillage : top-3, bonne plante
(tomate, pomme de terre ou poivron), sain ou malade, confiance moyenne sur les
bonnes et les mauvaises réponses, et part des erreurs faites avec plus de 90 %
de confiance. Comme 68 % des photos (743 sur 1 092) et 10 classes sur 15 sont
des tomates, un modèle qui répond toujours « tomate » trouve déjà la bonne
plante 68 % du temps : ce chiffre se lit par rapport à cette base.

## Résultats

Les chiffres sont dans [`docs/results/field/RESULTS.md`](results/field/RESULTS.md),
généré par le script.

À quoi s'attendre : dans l'article PlantDoc, des réseaux entraînés sur
PlantVillage puis testés sur PlantDoc tombent à 20-40 % d'exactitude sur des
feuilles recadrées (VGG16 19,7 %, InceptionV3 30,8 %, InceptionResNetV2
39,9 %) et à 15,1 % sur les photos entières pour VGG16. Notre évaluation
utilise les photos entières, le cas le plus difficile.

## Pourquoi le modèle échoue au champ

1. **Fond et contexte.** Sur PlantVillage, le fond est toujours uni. Le modèle
   n'a jamais appris à ignorer la terre, le ciel, les mains ou les autres
   feuilles. Sur le Grad-CAM des erreurs, chercher les cartes de chaleur posées
   à côté de la feuille.
2. **Échelle et cadrage.** PlantVillage montre une feuille qui remplit l'image.
   PlantDoc montre souvent une plante entière : les taches deviennent minuscules
   après le redimensionnement en 260 × 260.
3. **Lumière et couleur.** Ombres, contre-jour et balance des blancs changent
   les teintes jaunes et brunes qui distinguent plusieurs maladies (mildiou,
   alternariose, septoriose).
4. **Raccourcis appris.** Les photos PlantVillage d'une même classe viennent
   souvent de la même séance (même fond, même angle), et le jeu contient des
   quasi-doublons. Le modèle a pu apprendre ces indices plutôt que la maladie,
   ce que le split aléatoire ne détecte pas.
5. **Surconfiance.** Un softmax entraîné sur des images faciles donne souvent
   plus de 90 % de confiance à des réponses fausses. La mesure « erreurs à plus
   de 90 % » le chiffre.
6. **Bruit d'étiquetage.** PlantDoc vient d'images web annotées par des
   non-spécialistes ; une partie des erreurs vient des étiquettes elles-mêmes.

## Améliorations proposées (par impact attendu)

1. **Fine-tuning avec des photos de terrain.** Ajouter le `train/` de PlantDoc
   (ou d'autres photos réelles) à l'entraînement, en partant des poids actuels,
   et évaluer uniquement sur le `test/` de PlantDoc. Dans l'article PlantDoc,
   cette étape fait passer InceptionResNetV2 de 39,9 % à 70,5 % : c'est de loin
   le plus gros gain. Il faudra alors séparer l'évaluation de terrain (test
   PlantDoc seul) de l'entraînement.
2. **Isoler la feuille avant de classer.** Recadrer sur une feuille, avec un
   détecteur (le PlantDoc Object Detection Dataset fournit les boîtes) ou en
   demandant à l'utilisateur de cadrer dans l'app. Dans l'article, passer de
   la photo entière à la feuille recadrée double l'exactitude des modèles
   ajustés sur PlantDoc (29,7 % contre 60,4 % pour VGG16).
3. **Augmentations plus réalistes.** Remplacer le fond uni par des fonds
   naturels (la version segmentée de PlantVillage donne les masques), et
   ajouter variations de luminosité, de teinte et de saturation, flou, bruit
   JPEG et recadrages aléatoires plus forts (`RandomBrightness`,
   `RandomResizedCrop`, etc.). Peu coûteux, à faire en même temps que le point 1.
4. **Savoir dire « je ne sais pas ».** Calibrer les probabilités (temperature
   scaling sur la validation) et, dans la démo Gradio et l'app, afficher
   « photo incertaine, reprenez une feuille de près » sous un seuil de
   confiance. Cela ne change pas l'exactitude, mais évite des diagnostics faux
   affichés avec assurance.
5. **TTA (augmentation au test).** Moyenne des prédictions sur l'image, son
   miroir et un zoom central (`--tta`). Gain attendu faible, quelques points au
   mieux, mais gratuit à l'entraînement ; le notebook mesure l'écart.
6. **Split PlantVillage sans quasi-doublons.** Regrouper les images presque
   identiques avant le split pour obtenir un score de labo honnête. Cela
   n'améliore pas le modèle, mais rend le 97,4 % comparable.

Hors périmètre ici : ces pistes demandent un nouvel entraînement.
