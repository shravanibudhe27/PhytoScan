"""
predictor.py — Wraps the trained ML model for use in Flask.
Loaded once at app startup, reused for every prediction request.
"""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import json
import numpy as np
import cv2
from pathlib import Path


# ── Knowledge base ────────────────────────────────────────────────────
KNOWLEDGE_BASE = {
    ('Apple', 'Healthy'): {
        'cause': 'No disease detected.',
        'symptoms': 'Leaf appears normal with no visible infection.',
        'treatment': ['Maintain regular watering schedule',
                      'Apply balanced fertilizer seasonally',
                      'Monitor for early signs of disease']
    },
    ('Apple', 'Leaf_Spot'): {
        'cause': 'Fungal infection by Venturia inaequalis (Apple Scab).',
        'symptoms': 'Olive-green to brown velvety spots on leaves, premature leaf drop.',
        'treatment': ['Apply captan or myclobutanil fungicide',
                      'Remove and destroy fallen infected leaves',
                      'Prune for better air circulation',
                      'Avoid overhead irrigation']
    },
    ('Apple', 'Blight'): {
        'cause': 'Fungal infection causing black rot (Botryosphaeria obtusa).',
        'symptoms': 'Dark lesions on leaves, fruit mummification, cankers on branches.',
        'treatment': ['Remove and destroy infected plant material',
                      'Apply copper-based fungicide',
                      'Prune cankers 15cm below infection',
                      'Disinfect pruning tools between cuts']
    },
    ('Apple', 'Rust'): {
        'cause': 'Fungal pathogen Gymnosporangium juniperi-virginianae (Cedar Apple Rust).',
        'symptoms': 'Bright orange-yellow spots on upper leaf surface, tube-like spore structures below.',
        'treatment': ['Apply myclobutanil or propiconazole fungicide at bud break',
                      'Remove nearby juniper or cedar hosts if possible',
                      'Apply protective fungicide every 7-10 days during wet spring']
    },
    ('BitterGourd', 'Healthy'): {
        'cause': 'No disease detected.',
        'symptoms': 'Leaf appears normal with vibrant green color.',
        'treatment': ['Ensure adequate sunlight and watering',
                      'Apply nitrogen-rich fertilizer for leaf health']
    },
    ('BitterGourd', 'Powdery_Mildew'): {
        'cause': 'Fungal infection by Podosphaera xanthii in humid, dry conditions.',
        'symptoms': 'White powdery coating on leaves, yellowing, premature leaf drop.',
        'treatment': ['Apply sulfur-based or potassium bicarbonate fungicide',
                      'Spray neem oil solution weekly',
                      'Improve spacing between plants for air circulation',
                      'Avoid evening watering']
    },
    ('BitterGourd', 'Blight'): {
        'cause': 'Fusarium oxysporum soil-borne fungal pathogen causing vascular wilt.',
        'symptoms': 'Yellowing and wilting of leaves, brown vascular discoloration in stem.',
        'treatment': ['Remove and destroy infected plants',
                      'Solarize soil before replanting',
                      'Apply Trichoderma-based biological control',
                      'Use resistant varieties in next planting']
    },
    ('Blueberry', 'Healthy'): {
        'cause': 'No disease detected.',
        'symptoms': 'Leaf appears healthy.',
        'treatment': ['Maintain soil pH between 4.5-5.5',
                      'Apply acidic fertilizer seasonally']
    },
    ('Bottlegourd', 'Healthy'): {
        'cause': 'No disease detected.',
        'symptoms': 'Leaf appears normal.',
        'treatment': ['Regular watering and fertilization']
    },
    ('Bottlegourd', 'Blight'): {
        'cause': 'Colletotrichum orbiculare causing anthracnose in warm humid conditions.',
        'symptoms': 'Water-soaked lesions turning brown, irregular dark spots, fruit rot.',
        'treatment': ['Apply mancozeb or chlorothalonil fungicide',
                      'Remove infected leaves and fruits immediately',
                      'Avoid overhead watering', 'Use disease-free seeds']
    },
    ('Bottlegourd', 'Powdery_Mildew'): {
        'cause': 'Sphaerotheca fuliginea fungal infection in warm dry weather.',
        'symptoms': 'White powdery growth on both leaf surfaces.',
        'treatment': ['Spray wettable sulfur or neem oil',
                      'Remove heavily infected leaves', 'Increase plant spacing']
    },
    ('Cauliflower', 'Healthy'): {
        'cause': 'No disease detected.',
        'symptoms': 'Leaf appears healthy.',
        'treatment': ['Regular irrigation and balanced fertilization']
    },
    ('Cauliflower', 'Blight'): {
        'cause': 'Xanthomonas campestris causing black rot in warm wet conditions.',
        'symptoms': 'V-shaped yellow lesions from leaf edges, blackened veins.',
        'treatment': ['Apply copper oxychloride spray',
                      'Remove infected leaves immediately',
                      'Avoid working with wet plants',
                      'Use certified disease-free seeds']
    },
    ('Cauliflower', 'Powdery_Mildew'): {
        'cause': 'Erysiphe cruciferarum fungal infection.',
        'symptoms': 'White powdery patches on older leaves.',
        'treatment': ['Apply sulfur dust or spray',
                      'Remove affected leaves', 'Improve air circulation']
    },
    ('Cherry', 'Healthy'): {
        'cause': 'No disease detected.',
        'symptoms': 'Leaf appears healthy.',
        'treatment': ['Regular pruning and fertilization']
    },
    ('Cherry', 'Powdery_Mildew'): {
        'cause': 'Podosphaera clandestina fungal infection in warm dry conditions.',
        'symptoms': 'White powdery patches on young leaves, leaf curling and distortion.',
        'treatment': ['Apply sulfur or potassium bicarbonate fungicide',
                      'Remove infected shoots', 'Apply neem oil as preventive spray',
                      'Prune for open canopy and better airflow']
    },
    ('Chilli', 'Healthy'): {
        'cause': 'No disease detected.',
        'symptoms': 'Leaf appears healthy.',
        'treatment': ['Regular watering and potassium fertilization for fruit set']
    },
    ('Chilli', 'Blight'): {
        'cause': 'Xanthomonas campestris (bacterial spot) or viral curl infection.',
        'symptoms': 'Dark water-soaked spots, leaf curl, stunted growth.',
        'treatment': ['Apply copper-based bactericide',
                      'Remove and destroy infected plants',
                      'Control thrips and aphids that spread virus',
                      'Use resistant varieties']
    },
    ('Chilli', 'Leaf_Spot'): {
        'cause': 'Cercospora capsici fungal infection in humid conditions.',
        'symptoms': 'Circular brown spots with light centers and dark margins.',
        'treatment': ['Apply mancozeb or carbendazim fungicide',
                      'Remove infected leaves', 'Avoid overhead irrigation',
                      'Crop rotation with non-solanaceous plants']
    },
    ('Corn', 'Healthy'): {
        'cause': 'No disease detected.',
        'symptoms': 'Leaf appears healthy.',
        'treatment': ['Maintain adequate nitrogen levels', 'Ensure proper spacing']
    },
    ('Corn', 'Leaf_Spot'): {
        'cause': 'Cercospora zeae-maydis or Exserohilum turcicum fungal infection.',
        'symptoms': 'Long rectangular gray-tan lesions parallel to leaf veins.',
        'treatment': ['Apply strobilurin or triazole fungicide',
                      'Plant resistant hybrids',
                      'Rotate crops — avoid continuous corn',
                      'Till crop residue after harvest']
    },
    ('Corn', 'Rust'): {
        'cause': 'Puccinia sorghi fungal pathogen spreading via airborne spores.',
        'symptoms': 'Small golden-brown pustules scattered on both leaf surfaces.',
        'treatment': ['Apply propiconazole or azoxystrobin fungicide early',
                      'Plant resistant corn hybrids',
                      'Monitor fields from silking stage onwards']
    },
    ('Corn', 'Blight'): {
        'cause': 'Exserohilum turcicum causing Northern Leaf Blight.',
        'symptoms': 'Large cigar-shaped gray-green lesions on leaves.',
        'treatment': ['Apply triazole fungicide at tasseling',
                      'Use resistant hybrids', 'Destroy crop debris after harvest']
    },
    ('Cucumber', 'Healthy'): {
        'cause': 'No disease detected.',
        'symptoms': 'Leaf appears healthy.',
        'treatment': ['Maintain consistent moisture and trellising']
    },
    ('Cucumber', 'Blight'): {
        'cause': 'Colletotrichum orbiculare causing anthracnose lesions.',
        'symptoms': 'Circular water-soaked lesions that turn brown with yellow halos.',
        'treatment': ['Apply chlorothalonil or azoxystrobin fungicide',
                      'Remove infected plant debris',
                      'Use drip irrigation instead of overhead watering']
    },
    ('Cucumber', 'Powdery_Mildew'): {
        'cause': 'Podosphaera xanthii fungal infection favored by humid conditions.',
        'symptoms': 'White powdery coating starting on older leaves.',
        'treatment': ['Spray potassium bicarbonate or neem oil',
                      'Remove affected leaves',
                      'Improve greenhouse ventilation if indoor crop']
    },
    ('Eggplant', 'Healthy'): {
        'cause': 'No disease detected.',
        'symptoms': 'Leaf appears healthy.',
        'treatment': ['Regular irrigation and potassium-rich fertilization']
    },
    ('Eggplant', 'Blight'): {
        'cause': 'Begomovirus (whitefly-transmitted) or Verticillium dahliae soil fungus.',
        'symptoms': 'Yellowing, stunting, leaf curl, or vascular browning depending on pathogen.',
        'treatment': ['Control whitefly vectors with imidacloprid',
                      'Remove infected plants to prevent spread',
                      'Solarize soil to reduce Verticillium',
                      'Use certified disease-free transplants']
    },
    ('Eggplant', 'Leaf_Spot'): {
        'cause': 'Cercospora melongenae fungal infection in warm humid weather.',
        'symptoms': 'Circular brown spots with white centers on leaves.',
        'treatment': ['Apply copper oxychloride or mancozeb',
                      'Remove infected leaves promptly',
                      'Avoid working in field when wet']
    },
    ('Grape', 'Healthy'): {
        'cause': 'No disease detected.',
        'symptoms': 'Leaf appears healthy.',
        'treatment': ['Regular canopy management and balanced fertilization']
    },
    ('Grape', 'Blight'): {
        'cause': 'Guignardia bidwellii (Black Rot) or Plasmopara viticola (Esca).',
        'symptoms': 'Black rotted berries, brown leaf lesions with dark borders, wood staining.',
        'treatment': ['Apply mancozeb or captan at bud break',
                      'Remove mummified berries and infected canes',
                      'Ensure good canopy airflow through pruning',
                      'Apply systemic fungicide if Esca suspected']
    },
    ('Grape', 'Leaf_Spot'): {
        'cause': 'Isariopsis clavispora causing Isariopsis Leaf Spot.',
        'symptoms': 'Irregular brown spots on upper leaf surface, grayish growth below.',
        'treatment': ['Apply copper-based fungicide',
                      'Remove fallen infected leaves', 'Improve vineyard drainage']
    },
    ('Orange', 'Blight'): {
        'cause': 'Candidatus Liberibacter (HLB/Citrus Greening) spread by psyllid insects.',
        'symptoms': 'Asymmetric yellowing (blotchy mottle), small misshapen bitter fruit.',
        'treatment': ['Control Asian citrus psyllid with systemic insecticides',
                      'Remove and destroy infected trees — no cure exists',
                      'Plant certified HLB-free nursery stock',
                      'Apply nutritional sprays to manage symptoms']
    },
    ('Peach', 'Healthy'): {
        'cause': 'No disease detected.',
        'symptoms': 'Leaf appears healthy.',
        'treatment': ['Regular thinning, watering, and dormant oil spray']
    },
    ('Peach', 'Blight'): {
        'cause': 'Xanthomonas campestris pv. pruni causing bacterial spot.',
        'symptoms': 'Small water-soaked spots turning purple-brown with yellow halos, shot holes.',
        'treatment': ['Apply copper hydroxide during dormant season',
                      'Avoid high-nitrogen fertilization',
                      'Plant resistant varieties',
                      'Remove and destroy infected leaves']
    },
    ('Pepperbell', 'Healthy'): {
        'cause': 'No disease detected.',
        'symptoms': 'Leaf appears healthy.',
        'treatment': ['Consistent watering and calcium supplementation']
    },
    ('Pepperbell', 'Blight'): {
        'cause': 'Xanthomonas euvesicatoria causing bacterial spot on pepper.',
        'symptoms': 'Water-soaked spots becoming raised dark lesions with yellow halos.',
        'treatment': ['Apply copper-based bactericide at first sign',
                      'Avoid overhead irrigation',
                      'Use disease-free transplants', 'Rotate crops for 2-3 years']
    },
    ('Potato', 'Healthy'): {
        'cause': 'No disease detected.',
        'symptoms': 'Leaf appears healthy.',
        'treatment': ['Hill regularly, maintain soil moisture, watch for beetles']
    },
    ('Potato', 'Blight'): {
        'cause': 'Alternaria solani (Early Blight) or Phytophthora infestans (Late Blight).',
        'symptoms': 'Dark concentric ring lesions (early) or greasy water-soaked patches (late).',
        'treatment': ['Apply chlorothalonil (early) or metalaxyl+mancozeb (late) fungicide',
                      'Remove and destroy infected foliage immediately',
                      'Avoid overhead watering',
                      'Use certified disease-free seed potatoes']
    },
    ('Raspberry', 'Healthy'): {
        'cause': 'No disease detected.',
        'symptoms': 'Leaf appears healthy.',
        'treatment': ['Annual cane pruning and balanced fertilization']
    },
    ('Soybean', 'Healthy'): {
        'cause': 'No disease detected.',
        'symptoms': 'Leaf appears healthy.',
        'treatment': ['Inoculate seeds with Rhizobium, maintain adequate phosphorus']
    },
    ('Squash', 'Powdery_Mildew'): {
        'cause': 'Podosphaera xanthii fungal infection in dry warm weather.',
        'symptoms': 'White powdery spots on leaves and stems, leaf yellowing.',
        'treatment': ['Apply neem oil or potassium bicarbonate spray',
                      'Remove heavily infected leaves',
                      'Water at base — avoid wetting foliage',
                      'Plant resistant varieties']
    },
    ('Strawberry', 'Healthy'): {
        'cause': 'No disease detected.',
        'symptoms': 'Leaf appears healthy.',
        'treatment': ['Mulch around plants, remove runners, apply balanced feed']
    },
    ('Strawberry', 'Blight'): {
        'cause': 'Diplocarpon earlianum causing leaf scorch in wet conditions.',
        'symptoms': 'Irregular purple-red spots merging into large scorched blotches.',
        'treatment': ['Apply captan or thiram fungicide',
                      'Remove old infected leaves before new growth',
                      'Improve air circulation by removing runners',
                      'Avoid overhead irrigation']
    },
    ('Tomato', 'Healthy'): {
        'cause': 'No disease detected.',
        'symptoms': 'Leaf appears healthy.',
        'treatment': ['Stake plants, remove suckers, water at base']
    },
    ('Tomato', 'Blight'): {
        'cause': 'Alternaria solani, Phytophthora infestans, or viral/bacterial pathogens.',
        'symptoms': 'Dark lesions, leaf curl, yellowing, or mosaic patterns depending on pathogen.',
        'treatment': ['Apply chlorothalonil or copper fungicide/bactericide',
                      'Remove infected plant material immediately',
                      'Control insect vectors (spider mites, whitefly)',
                      'Avoid overhead watering',
                      'Use resistant varieties for next season']
    },
    ('Tomato', 'Leaf_Spot'): {
        'cause': 'Septoria lycopersici, Corynespora cassiicola, or Alternaria alternata.',
        'symptoms': 'Circular spots with dark margins and lighter centers, severe defoliation.',
        'treatment': ['Apply mancozeb or chlorothalonil fungicide',
                      'Remove lower infected leaves',
                      'Mulch soil to prevent spore splash',
                      'Rotate tomato crops every 2-3 years']
    },
    ('Turmeric', 'Healthy'): {
        'cause': 'No disease detected.',
        'symptoms': 'Leaf appears healthy.',
        'treatment': ['Apply organic mulch and maintain soil moisture']
    },
    ('Turmeric', 'Blight'): {
        'cause': 'Aphis gossypii (aphids) infestation or fungal blotch infection.',
        'symptoms': 'Yellowing with honeydew deposits (aphids) or brown irregular blotches.',
        'treatment': ['Apply neem oil or insecticidal soap for aphids',
                      'Apply mancozeb for fungal blotch',
                      'Remove heavily infected leaves',
                      'Encourage natural predators like ladybirds']
    },
    ('Turmeric', 'Leaf_Spot'): {
        'cause': 'Colletotrichum capsici or Taphrina maculans fungal infection.',
        'symptoms': 'Oval brown spots with yellow margins on leaf surface.',
        'treatment': ['Apply Bordeaux mixture or mancozeb spray',
                      'Remove infected leaves',
                      'Avoid waterlogging around rhizomes']
    },
}

DEFAULT_INFO = {
    'cause'    : 'Pathogen details not available in knowledge base.',
    'symptoms' : 'Visible disease symptoms detected on leaf.',
    'treatment': ['Consult local agricultural extension service',
                  'Apply broad-spectrum fungicide as precaution',
                  'Remove and isolate infected plant material']
}


# ── Severity estimation ───────────────────────────────────────────────
def estimate_severity(img_bgr):
    img = img_bgr.copy()
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    green_mask = cv2.inRange(hsv, np.array([25, 30, 30]),  np.array([95, 255, 255]))
    yg_mask    = cv2.inRange(hsv, np.array([15, 30, 30]),  np.array([25, 255, 255]))
    leaf_mask  = cv2.bitwise_or(green_mask, yg_mask)

    kernel     = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    leaf_clean = cv2.morphologyEx(leaf_mask, cv2.MORPH_CLOSE, kernel, iterations=3)
    leaf_clean = cv2.morphologyEx(leaf_clean, cv2.MORPH_OPEN,  kernel, iterations=2)

    contours, _ = cv2.findContours(leaf_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        leaf_area_mask = np.ones(img.shape[:2], dtype=np.uint8) * 255
    else:
        largest = max(contours, key=cv2.contourArea)
        leaf_area_mask = np.zeros(img.shape[:2], dtype=np.uint8)
        cv2.drawContours(leaf_area_mask, [largest], -1, 255, thickness=cv2.FILLED)

    leaf_pixel_count = max(np.sum(leaf_area_mask > 0), 1)

    dis_mask = (
        cv2.inRange(hsv, np.array([0,  30, 30]),  np.array([15, 255, 200])) |
        cv2.inRange(hsv, np.array([160, 30, 30]), np.array([180, 255, 200])) |
        cv2.inRange(hsv, np.array([15, 20, 80]),  np.array([30, 180, 220]))
    )
    dis_inside = cv2.bitwise_and(dis_mask, leaf_area_mask)
    infected_pct = min((np.sum(dis_inside > 0) / leaf_pixel_count) * 100, 100.0)

    if   infected_pct <= 25: severity = 'Mild'
    elif infected_pct <= 50: severity = 'Moderate'
    elif infected_pct <= 75: severity = 'Severe'
    else:                    severity = 'Critical'

    return severity, round(infected_pct, 1)


# ── PlantPredictor class ──────────────────────────────────────────────
class PlantPredictor:
    """Loaded once at app startup. Thread-safe for Flask."""

    def __init__(self, model_path, label_maps_path):
        import tensorflow as tf
        from tensorflow import keras

        for gpu in tf.config.list_physical_devices('GPU'):
            tf.config.experimental.set_memory_growth(gpu, True)

        self.model = keras.models.load_model(str(model_path))

        with open(label_maps_path) as f:
            maps = json.load(f)

        self.idx_to_species = maps['idx_to_species']
        self.idx_to_disease = maps['idx_to_disease']
        self.img_size       = (224, 224)
        print(f'PlantPredictor ready — {len(self.idx_to_species)} species, {len(self.idx_to_disease)} diseases')

    def predict(self, image_path):
        """
        Run full prediction pipeline on image_path.
        Returns dict with all prediction fields.
        """
        # Load + preprocess
        img_bgr  = cv2.imread(str(image_path))
        if img_bgr is None:
            raise ValueError(f'Cannot read image: {image_path}')

        img_rgb  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_res  = cv2.resize(img_rgb, self.img_size, interpolation=cv2.INTER_AREA)
        img_blur = cv2.GaussianBlur(img_res, (3, 3), 0)
        img_norm = img_blur.astype(np.float32) / 255.0

        # CNN predict
        batch = np.expand_dims(img_norm, axis=0)
        spe_probs, dis_probs = self.model.predict(batch, verbose=0)

        spe_idx  = int(np.argmax(spe_probs[0]))
        dis_idx  = int(np.argmax(dis_probs[0]))
        species  = self.idx_to_species[str(spe_idx)]
        disease  = self.idx_to_disease[str(dis_idx)]
        spe_conf = round(float(spe_probs[0][spe_idx]) * 100, 1)
        dis_conf = round(float(dis_probs[0][dis_idx]) * 100, 1)

        # Severity
        img_resized_bgr = cv2.resize(img_bgr, self.img_size)
        if disease == 'Healthy':
            severity, infected_pct = 'None', 0.0
        else:
            severity, infected_pct = estimate_severity(img_resized_bgr)

        # Knowledge base
        info = KNOWLEDGE_BASE.get((species, disease), DEFAULT_INFO)

        return {
            'species'            : species,
            'species_confidence' : spe_conf,
            'disease'            : disease,
            'disease_confidence' : dis_conf,
            'severity'           : severity,
            'infected_pct'       : infected_pct,
            'cause'              : info['cause'],
            'symptoms'           : info['symptoms'],
            'treatment'          : info['treatment'],
        }
