from datetime import datetime, timezone
from sqlalchemy.orm import Session
from app.db.models import DiseaseInformation
from app.core.logging_config import logger

def utcnow():
    return datetime.now(timezone.utc)

# Authoritative 38-class botanical pathology & crop health knowledge base
# Mapped directly to artifacts/class_names.json (PlantVillage 38-class taxonomy)
DISEASE_SEED_DATA = [
    # ------------------ APPLE ------------------
    {
        "model_class_name": "Apple___Apple_scab",
        "plant_name": "Apple",
        "disease_name": "Apple Scab",
        "display_name": "Apple Apple Scab",
        "is_healthy": False,
        "information_available": True,
        "description": "Apple scab is caused by the ascomycete fungus Venturia inaequalis. It is one of the most economically damaging diseases of apples in humid temperate fruit-growing regions.",
        "symptoms": "Dull olive-green to brownish velvety spots on leaves, becoming darker, corky, and distorted as they mature. Severe infections cause premature defoliation.",
        "general_management": "Rake and shred or compost fallen orchard leaves to accelerate overwintering fungal breakdown. Ensure annual canopy pruning to maximize sunlight and rapid leaf drying.",
        "prevention": "Plant scab-resistant cultivars (e.g., Liberty, Freedom, Enterprise). Monitor local degree-day Mills infection models for timely bio-fungicide protection.",
        "source": "Cornell University Cooperative Extension / Penn State Extension",
        "source_url": "https://extension.psu.edu/apple-scab",
    },
    {
        "model_class_name": "Apple___Black_rot",
        "plant_name": "Apple",
        "disease_name": "Black Rot",
        "display_name": "Apple Black Rot (Frogeye Leaf Spot)",
        "is_healthy": False,
        "information_available": True,
        "description": "Black rot is caused by Botryosphaeria obtusa. The fungus attacks fruit, woody branches (cankers), and foliage, where it is known as frogeye leaf spot.",
        "symptoms": "Small purple leaf spots that enlarge into circular lesions with light brown to tan centers surrounded by dark purple borders, resembling a frog's eye.",
        "general_management": "Prune out dead wood, cankered twigs, and mummified fruit from trees and dispose of them outside the orchard. Maintain balanced soil fertility.",
        "prevention": "Avoid mechanical trunk and bark injuries. Ensure proper tree vigor and prune during dormant periods.",
        "source": "Purdue University Extension / Ohio State University Extension",
        "source_url": "https://ohioline.osu.edu/factsheet/plpath-fru-02",
    },
    {
        "model_class_name": "Apple___Cedar_apple_rust",
        "plant_name": "Apple",
        "disease_name": "Cedar Apple Rust",
        "display_name": "Apple Cedar Apple Rust",
        "is_healthy": False,
        "information_available": True,
        "description": "Caused by Gymnosporangium juniperi-virginianae. It requires two alternate hosts (apples/crabapples and eastern red cedar/juniper) to complete its heteroecious life cycle.",
        "symptoms": "Bright yellow-orange or reddish spots on upper leaf surfaces that later develop small black pycnia; tube-like fungal aecia emerge on leaf undersides shedding spores.",
        "general_management": "Remove nearby eastern red cedar trees or prune out cedar galls within several hundred yards of the orchard if feasible before spring spore dispersal.",
        "prevention": "Select rust-resistant apple cultivars. Maintain physical buffer separation from Juniperus virginiana when designing orchards.",
        "source": "University of Missouri Extension / USDA ARS",
        "source_url": "https://extension.missouri.edu/publications/g6024",
    },
    {
        "model_class_name": "Apple___healthy",
        "plant_name": "Apple",
        "disease_name": "Healthy",
        "display_name": "Apple Healthy",
        "is_healthy": True,
        "information_available": True,
        "description": "The apple foliage displays normal vigorous growth, uniform emerald coloration, crisp margins, and an absence of fungal, bacterial, or viral lesions.",
        "symptoms": "Turgid, unblemished leaf blades with intact venation, smooth margins, and no necrotic or chlorotic spotting.",
        "general_management": "Follow seasonal orchard management, dormant pruning, balanced macronutrient fertilization, and routine scouting for early pest emergence.",
        "prevention": "Adhere to integrated pest management (IPM) protocols and maintain soil organic health.",
        "source": "University Agricultural Extension Good Agricultural Practices (GAP)",
        "source_url": None,
    },
    # ------------------ BLUEBERRY ------------------
    {
        "model_class_name": "Blueberry___healthy",
        "plant_name": "Blueberry",
        "disease_name": "Healthy",
        "display_name": "Blueberry Healthy",
        "is_healthy": True,
        "information_available": True,
        "description": "Healthy blueberry foliage displays uniform deep-green coloration and vigor without necrotic spots, mummification, or marginal leaf scorching.",
        "symptoms": "Clean, glossy, turgid leaves with normal shoot extension and absence of fungal spots or systemic virus mottling.",
        "general_management": "Maintain acidic soil pH (4.5 to 5.5), consistent pine bark or sawdust mulching, uniform drip irrigation, and regular pest surveillance.",
        "prevention": "Plant certified virus-indexed nursery stock; use drip irrigation to avoid foliar moisture duration.",
        "source": "Michigan State University Extension / NC State Extension",
        "source_url": "https://www.canr.msu.edu/blueberries/",
    },
    # ------------------ CHERRY ------------------
    {
        "model_class_name": "Cherry_(including_sour)___Powdery_mildew",
        "plant_name": "Cherry (including sour)",
        "disease_name": "Powdery Mildew",
        "display_name": "Cherry Powdery Mildew",
        "is_healthy": False,
        "information_available": True,
        "description": "Powdery mildew of sweet and sour cherry is caused by the obligate biotrophic fungus Podosphaera clandestina. It is common on young foliage during warm, dry days with high relative humidity.",
        "symptoms": "White to light grayish powdery fungal patches on young foliage and shoots, causing upward curling, distortion, and premature senescence of terminal leaves.",
        "general_management": "Prune dense tree canopies to improve air circulation and sunlight penetration; avoid excessive late-season nitrogen applications that stimulate tender susceptible flushes.",
        "prevention": "Apply protective horticultural oils, sulfur, or registered biologicals during early shoot growth according to local university advisory models.",
        "source": "Washington State University Tree Fruit Extension / UC IPM",
        "source_url": "https://ipm.ucanr.edu/agriculture/cherry/powdery-mildew/",
    },
    {
        "model_class_name": "Cherry_(including_sour)___healthy",
        "plant_name": "Cherry (including sour)",
        "disease_name": "Healthy",
        "display_name": "Cherry Healthy",
        "is_healthy": True,
        "information_available": True,
        "description": "Vigorous cherry foliage showing healthy dark green lamina with characteristic serrated margins and no signs of shot hole, leaf spot, or mildew.",
        "symptoms": "Clean green leaves, firm petioles, absence of chlorotic halos or powdery fungal mycelium.",
        "general_management": "Maintain balanced orchard nutrition, dormant pruning, and regular scouting for foliar pathogens.",
        "prevention": "Practice clean orchard sanitation and adhere to integrated fruit production guidelines.",
        "source": "University Agricultural Extension Good Agricultural Practices (GAP)",
        "source_url": None,
    },
    # ------------------ CORN (MAIZE) ------------------
    {
        "model_class_name": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
        "plant_name": "Corn (Maize)",
        "disease_name": "Cercospora Leaf Spot (Gray Leaf Spot)",
        "display_name": "Corn Gray Leaf Spot",
        "is_healthy": False,
        "information_available": True,
        "description": "Gray leaf spot is caused by Cercospora zeae-maydis. It is one of the most significant foliar diseases of maize worldwide, favored by extended warm, overcast, and humid conditions.",
        "symptoms": "Rectangular, blocky tan-to-gray lesions restricted between leaf veins with sharp parallel borders, gradually expanding to blighted foliage.",
        "general_management": "Incorporate crop debris through conservation tillage where appropriate to accelerate stalk decomposition; avoid continuous corn cropping.",
        "prevention": "Select resistant or moderately resistant corn hybrids; implement at least 1-2 year rotation to non-host crops such as soybeans.",
        "source": "Purdue University Extension / Iowa State University Extension",
        "source_url": "https://extension.entm.purdue.edu/fieldcropsipm/diseases/gray-leaf-spot.php",
    },
    {
        "model_class_name": "Corn_(maize)___Common_rust_",
        "plant_name": "Corn (Maize)",
        "disease_name": "Common Rust",
        "display_name": "Corn Common Rust",
        "is_healthy": False,
        "information_available": True,
        "description": "Common rust is caused by the fungus Puccinia sorghi. It develops during periods of cool temperatures (60-77°F) combined with high relative humidity and dews.",
        "symptoms": "Elongated golden-brown to cinnamon-brown pustules (uredinia) scattered across both upper and lower leaf surfaces, erupting through leaf epidermal layers.",
        "general_management": "Most commercial dent corn hybrids carry partial resistance. Scout fields regularly to evaluate disease severity relative to reproductive grain-fill stages.",
        "prevention": "Plant rust-resistant corn hybrids and adhere to recommended plant population densities.",
        "source": "Iowa State University Extension / University of Illinois Extension",
        "source_url": "https://cropwatch.unl.edu/plantdisease/corn/common-rust",
    },
    {
        "model_class_name": "Corn_(maize)___Northern_Leaf_Blight",
        "plant_name": "Corn (Maize)",
        "disease_name": "Northern Leaf Blight",
        "display_name": "Corn Northern Leaf Blight",
        "is_healthy": False,
        "information_available": True,
        "description": "Northern corn leaf blight is caused by Setosphaeria turcica (Exserohilum turcicum). It threatens the photosynthetic leaf canopy during kernel fill in moderate, wet conditions.",
        "symptoms": "Long, elliptical, cigar-shaped, grayish-green or tan lesions running parallel to leaf veins, occasionally coalescing to scorch entire leaf blades.",
        "general_management": "Incorporate or bury crop residue after harvest to reduce primary inoculum reserves in the soil.",
        "prevention": "Select corn hybrids with specific Ht-gene or polygenic resistance; rotate crops with non-grass species.",
        "source": "Purdue University Extension / Ohio State University Extension",
        "source_url": "https://ohioline.osu.edu/factsheet/plpath-cer-10",
    },
    {
        "model_class_name": "Corn_(maize)___healthy",
        "plant_name": "Corn (Maize)",
        "disease_name": "Healthy",
        "display_name": "Corn Healthy",
        "is_healthy": True,
        "information_available": True,
        "description": "Strong corn leaf blade with deep green pigmentation and no visible pustules, elliptical blights, or stripes.",
        "symptoms": "Smooth, well-expanded leaf tissue with clear parallel venation and zero necrotic spotting.",
        "general_management": "Ensure adequate nitrogen supply, optimal planting depth, and weed management.",
        "prevention": "Follow sound crop rotations and balanced soil nutrient programs.",
        "source": "University Agricultural Extension Good Agricultural Practices (GAP)",
        "source_url": None,
    },
    # ------------------ GRAPE ------------------
    {
        "model_class_name": "Grape___Black_rot",
        "plant_name": "Grape",
        "disease_name": "Black Rot",
        "display_name": "Grape Black Rot",
        "is_healthy": False,
        "information_available": True,
        "description": "Grape black rot is caused by Guignardia bidwellii. Capable of destroying entire vine fruit clusters if left unmanaged in warm, humid weather.",
        "symptoms": "Small, circular reddish-brown spots on leaves with dark borders and tiny black fruiting bodies (pycnidia) arranged inside rings; infected berries shrivel into hard black mummies.",
        "general_management": "Remove mummified berries and infected canes during winter pruning. Maintain open vine canopy for air movement.",
        "prevention": "Prune for maximum airflow; train shoots onto wire trellises to keep foliage away from soil splash.",
        "source": "Cornell University Cooperative Extension / UC IPM",
        "source_url": "https://ohioline.osu.edu/factsheet/plpath-fru-24",
    },
    {
        "model_class_name": "Grape___Esca_(Black_Measles)",
        "plant_name": "Grape",
        "disease_name": "Esca (Black Measles)",
        "display_name": "Grape Esca (Black Measles)",
        "is_healthy": False,
        "information_available": True,
        "description": "A complex fungal trunk disease involving Phaeomoniella chlamydospora, Phaeoacremonium minimum, and Fomitiporia species.",
        "symptoms": "Interveinal chlorosis and necrosis creating a distinctive 'tiger-stripe' pattern on leaves; dark spotting on berries ('black measles').",
        "general_management": "Disinfect pruning shears between vine rows. Avoid large pruning cuts during wet periods when fungal spores disperse.",
        "prevention": "Protect fresh pruning wounds with wound sealants. Replace declining vines with tested clean nursery stock.",
        "source": "University of California Statewide IPM Program",
        "source_url": "https://ipm.ucanr.edu/agriculture/grape/esca-black-measles/",
    },
    {
        "model_class_name": "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
        "plant_name": "Grape",
        "disease_name": "Leaf Blight (Isariopsis Leaf Spot)",
        "display_name": "Grape Isariopsis Leaf Blight",
        "is_healthy": False,
        "information_available": True,
        "description": "Caused by Phaeoisariopsis clavispora (formerly Isariopsis clavispora). Occurs late in the growing season in humid vineyard climates.",
        "symptoms": "Irregular reddish-brown necrotic spots with distinct dark margins on leaf blades; under severe infection, premature yellowing and defoliation occur.",
        "general_management": "Manage vine canopy density to maximize air movement and rapid drying; shred or plow under infected fallen leaves during dormancy.",
        "prevention": "Standard post-bloom protective fungicide schedules implemented for other grape foliar diseases generally provide suppression.",
        "source": "FAO / University of Florida IFAS Extension",
        "source_url": "https://edis.ifas.ufl.edu/",
    },
    {
        "model_class_name": "Grape___healthy",
        "plant_name": "Grape",
        "disease_name": "Healthy",
        "display_name": "Grape Healthy",
        "is_healthy": True,
        "information_available": True,
        "description": "Healthy vine leaf blade exhibiting characteristic lobing, vibrant green appearance, and strong venation.",
        "symptoms": "Absence of leaf scorch, interveinal necrosis, or fungal spots.",
        "general_management": "Apply balanced canopy management, shoot thinning, and timely irrigation.",
        "prevention": "Regularly monitor vineyards and maintain soil biological vitality.",
        "source": "University Agricultural Extension Good Agricultural Practices (GAP)",
        "source_url": None,
    },
    # ------------------ ORANGE ------------------
    {
        "model_class_name": "Orange___Haunglongbing_(Citrus_greening)",
        "plant_name": "Orange",
        "disease_name": "Huanglongbing (Citrus Greening)",
        "display_name": "Citrus Huanglongbing (Greening)",
        "is_healthy": False,
        "information_available": True,
        "description": "Huanglongbing is caused by the fastidious phloem-limited bacterium Candidatus Liberibacter asiaticus, vectored by the Asian citrus psyllid (Diaphorina citri). Severe economic threat to citrus.",
        "symptoms": "Asymmetric blotchy mottle chlorosis on leaves crossing veins; small, lopsided fruit that fails to color properly, remaining sour and bitter.",
        "general_management": "Rogue out and immediately destroy infected trees to eliminate inoculum reservoirs for vectors; supply supplemental foliar nutrition to mitigate root decline.",
        "prevention": "Plant certified pathogen-free nursery stock in screened propagation structures; control Asian citrus psyllid vector populations systematically.",
        "source": "USDA APHIS / University of Florida IFAS Extension",
        "source_url": "https://www.aphis.usda.gov/plant-pests-diseases/citrus-diseases/citrus-greening",
    },
    # ------------------ PEACH ------------------
    {
        "model_class_name": "Peach___Bacterial_spot",
        "plant_name": "Peach",
        "disease_name": "Bacterial Spot",
        "display_name": "Peach Bacterial Spot",
        "is_healthy": False,
        "information_available": True,
        "description": "Caused by Xanthomonas arboricola pv. pruni. Prevalent in warm, windy, and sandy orchard regions with frequent rainfall.",
        "symptoms": "Small, angular, water-soaked spots on leaves that turn purple-brown and drop out, leaving a ragged 'shot hole' appearance and causing defoliation.",
        "general_management": "Maintain balanced tree vigor avoiding excessive nitrogen fertilization; plant windbreaks in sandy sites to reduce wind-blown sand abrasions.",
        "prevention": "Choose resistant or tolerant peach cultivars (e.g., Candor, Biscoe); apply dormant copper sprays before bud swell.",
        "source": "Clemson University Cooperative Extension / Penn State Extension",
        "source_url": "https://extension.psu.edu/bacterial-spot-of-stone-fruit",
    },
    {
        "model_class_name": "Peach___healthy",
        "plant_name": "Peach",
        "disease_name": "Healthy",
        "display_name": "Peach Healthy",
        "is_healthy": True,
        "information_available": True,
        "description": "Healthy peach foliage showing bright green, lanceolate leaves without shot-hole perforations, leaf curl distortion, or chlorosis.",
        "symptoms": "None. Foliage is intact with clean, unblemished leaf blades and robust petiole attachments.",
        "general_management": "Follow routine peach orchard management, annual thinning, and timely irrigation.",
        "prevention": "Apply standard dormant fungicide sprays for leaf curl prevention and practice orchard sanitation.",
        "source": "University Agricultural Extension Good Agricultural Practices (GAP)",
        "source_url": None,
    },
    # ------------------ PEPPER (BELL) ------------------
    {
        "model_class_name": "Pepper,_bell___Bacterial_spot",
        "plant_name": "Pepper (Bell)",
        "disease_name": "Bacterial Spot",
        "display_name": "Bell Pepper Bacterial Spot",
        "is_healthy": False,
        "information_available": True,
        "description": "Caused by Xanthomonas euvesicatoria. Common in warm, humid pepper cultivation regions worldwide.",
        "symptoms": "Small, yellowish-green blister-like spots that darken to brown with necrotic centers on foliage, leading to premature leaf drop.",
        "general_management": "Avoid overhead watering; use drip lines. Disinfect trellises, pruning tools, and stakes.",
        "prevention": "Use hot water-treated seed or certified clean transplants. Rotate crops away from solanaceous species for at least two seasons.",
        "source": "Purdue University Extension / University of Florida IFAS",
        "source_url": "https://edis.ifas.ufl.edu/publication/vh047",
    },
    {
        "model_class_name": "Pepper,_bell___healthy",
        "plant_name": "Pepper (Bell)",
        "disease_name": "Healthy",
        "display_name": "Bell Pepper Healthy",
        "is_healthy": True,
        "information_available": True,
        "description": "Healthy bell pepper leaf showing vibrant deep-green lamina, smooth margins, and robust cellular structure.",
        "symptoms": "No discoloration, spotting, or leaf puckering observed.",
        "general_management": "Ensure proper calcium availability to avoid physiological disorders, maintain moisture balance.",
        "prevention": "Implement standard integrated pest management (IPM) protocols.",
        "source": "University Agricultural Extension Good Agricultural Practices (GAP)",
        "source_url": None,
    },
    # ------------------ POTATO ------------------
    {
        "model_class_name": "Potato___Early_blight",
        "plant_name": "Potato",
        "disease_name": "Early Blight",
        "display_name": "Potato Early Blight",
        "is_healthy": False,
        "information_available": True,
        "description": "Caused by Alternaria solani, impacting potato foliage and potentially reducing tuber bulking efficiency.",
        "symptoms": "Target-pattern brown spots with concentric ridges on older leaves, leading to yellowing and premature leaf senescence.",
        "general_management": "Ensure adequate nitrogen and potassium fertility; stressed plants are more susceptible. Remove crop residue post-harvest.",
        "prevention": "Utilize certified seed tubers. Maintain a 3-year crop rotation schedule with non-host crops.",
        "source": "University of Wisconsin-Madison Extension / USDA ARS",
        "source_url": "https://vegpath.plantpath.wisc.edu/diseases/potato-early-blight/",
    },
    {
        "model_class_name": "Potato___Late_blight",
        "plant_name": "Potato",
        "disease_name": "Late Blight",
        "display_name": "Potato Late Blight",
        "is_healthy": False,
        "information_available": True,
        "description": "Caused by Phytophthora infestans. Infamous for rapid defoliation and tuber rotting in wet, temperate conditions.",
        "symptoms": "Dark brown, greasy, water-soaked lesions that spread rapidly across leaves and stems, with white sporulation under humid canopies.",
        "general_management": "Destroy volunteer potato plants and cull piles. Eliminate infected tops before harvest to prevent tuber contamination.",
        "prevention": "Plant resistant cultivars, monitor blight forecast models, and implement sound canopy aeration strategies.",
        "source": "Cornell University Extension / USDA ARS",
        "source_url": "https://blogs.cornell.edu/livegpath/gallery/potatoes/late-blight-on-potatoes/",
    },
    {
        "model_class_name": "Potato___healthy",
        "plant_name": "Potato",
        "disease_name": "Healthy",
        "display_name": "Potato Healthy",
        "is_healthy": True,
        "information_available": True,
        "description": "Vigorous potato foliage with complete photosynthetic capacity and no signs of bacterial, fungal, or viral infestation.",
        "symptoms": "Clean green leaves, firm stems, absence of blight spots or systemic curling.",
        "general_management": "Provide consistent hilling, uniform soil moisture, and regular pest surveillance.",
        "prevention": "Source high-grade certified seed tubers and practice strict sanitary field hygiene.",
        "source": "University Agricultural Extension Good Agricultural Practices (GAP)",
        "source_url": None,
    },
    # ------------------ RASPBERRY ------------------
    {
        "model_class_name": "Raspberry___healthy",
        "plant_name": "Raspberry",
        "disease_name": "Healthy",
        "display_name": "Raspberry Healthy",
        "is_healthy": True,
        "information_available": True,
        "description": "Robust raspberry canes and compound leaves with distinct serrations, vibrant green surface, and silvery-white underside without rust or cane blight.",
        "symptoms": "Clean leaves without yellow stippling, cane cankers, or anthracnose spotting.",
        "general_management": "Trellis canes for canopy aeration, prune out spent floricanes post-harvest, and provide consistent moisture with drip lines.",
        "prevention": "Plant certified virus-free rootstock; inspect yearly for phytophthora root rot symptoms in heavy soils.",
        "source": "Oregon State University Extension / Cornell Berry Team",
        "source_url": "https://extension.oregonstate.edu/berry-production",
    },
    # ------------------ SOYBEAN ------------------
    {
        "model_class_name": "Soybean___healthy",
        "plant_name": "Soybean",
        "disease_name": "Healthy",
        "display_name": "Soybean Healthy",
        "is_healthy": True,
        "information_available": True,
        "description": "Clean trifoliolate soybean leaves displaying uniform emerald coloration, healthy leaf architecture, and no frogeye or bacterial pustule lesions.",
        "symptoms": "No chlorotic spotting, mosaic distortion, or vein clearing observed.",
        "general_management": "Maintain balanced soil potassium and phosphorus fertility, ensure good drainage, and conduct regular scouting throughout reproductive stages.",
        "prevention": "Use certified seed with disease-resistance packages and rotate with non-legume crops.",
        "source": "Iowa State University Extension / Purdue Extension",
        "source_url": "https://crops.extension.iastate.edu/cropnews",
    },
    # ------------------ SQUASH ------------------
    {
        "model_class_name": "Squash___Powdery_mildew",
        "plant_name": "Squash",
        "disease_name": "Powdery Mildew",
        "display_name": "Squash Powdery Mildew",
        "is_healthy": False,
        "information_available": True,
        "description": "Caused by Podosphaera xanthii (syn. Sphaerotheca fuliginea). Extremely common foliar disease of cucurbits worldwide.",
        "symptoms": "Talcum-powder-like white fungal colonies on both upper and lower leaf surfaces, petioles, and stems; infected foliage turns yellow, browns, and dies prematurely.",
        "general_management": "Space squash plants adequately to promote air circulation; avoid excess nitrogen fertility that produces dense canopy shade.",
        "prevention": "Plant powdery mildew-tolerant or resistant cucurbit varieties; begin preventive bio-fungicide or horticultural oil applications at first local report.",
        "source": "Cornell University Vegetable Pathology / University of Massachusetts Extension",
        "source_url": "https://ag.umass.edu/vegetable/fact-sheets/cucurbit-powdery-mildew",
    },
    # ------------------ STRAWBERRY ------------------
    {
        "model_class_name": "Strawberry___Leaf_scorch",
        "plant_name": "Strawberry",
        "disease_name": "Leaf Scorch",
        "display_name": "Strawberry Leaf Scorch",
        "is_healthy": False,
        "information_available": True,
        "description": "Caused by the fungus Diplocarpon earlianum. Prevalent in humid growing seasons on established strawberry plantings.",
        "symptoms": "Irregular purplish-red blotches on upper leaf surfaces that enlarge and coalesce without clear white centers; leaves appear burned or scorched as tissues dry.",
        "general_management": "Renovate strawberry beds promptly after harvest by mowing and removing old foliage; avoid overhead irrigation during evening hours.",
        "prevention": "Plant certified disease-free transplants; select resistant strawberry cultivars and use clean straw mulch.",
        "source": "Ohio State University Extension / NC State Extension",
        "source_url": "https://ohioline.osu.edu/factsheet/plpath-fru-34",
    },
    {
        "model_class_name": "Strawberry___healthy",
        "plant_name": "Strawberry",
        "disease_name": "Healthy",
        "display_name": "Strawberry Healthy",
        "is_healthy": True,
        "information_available": True,
        "description": "Healthy trifoliate strawberry leaves exhibiting glossy green surface, intact margins, and clean petioles with no leaf spot or scorch.",
        "symptoms": "Absence of purplish blotches, angular leaf spots, or powdery mildew coatings.",
        "general_management": "Provide consistent moisture via drip irrigation, maintain pine needle or straw mulches, and renovate matted rows post-harvest.",
        "prevention": "Source certified pathogen-tested runner plants; practice good field sanitation and crop rotation.",
        "source": "University Agricultural Extension Good Agricultural Practices (GAP)",
        "source_url": None,
    },
    # ------------------ TOMATO ------------------
    {
        "model_class_name": "Tomato___Bacterial_spot",
        "plant_name": "Tomato",
        "disease_name": "Bacterial Spot",
        "display_name": "Tomato Bacterial Spot",
        "is_healthy": False,
        "information_available": True,
        "description": "Bacterial spot is caused by Xanthomonas species. It affects all above-ground portions of the tomato plant, favored by warm, rainy weather.",
        "symptoms": "Small, circular, water-soaked, dark lesions that may develop a yellow halo. Centers of older spots may dry out and crack.",
        "general_management": "Avoid working in fields when foliage is wet to prevent mechanical transmission. Disinfect tools and stakes between uses.",
        "prevention": "Use certified pathogen-free seeds and transplants. Practice crop rotation with non-host crops.",
        "source": "University of Florida IFAS Extension / Purdue Extension",
        "source_url": "https://edis.ifas.ufl.edu/publication/vh047",
    },
    {
        "model_class_name": "Tomato___Early_blight",
        "plant_name": "Tomato",
        "disease_name": "Early Blight",
        "display_name": "Tomato Early Blight",
        "is_healthy": False,
        "information_available": True,
        "description": "Early blight is caused by the fungal pathogen Alternaria solani. It primarily affects older foliage first before spreading upward.",
        "symptoms": "Dark brown to black necrotic spots with characteristic concentric rings producing a target-board pattern, often surrounded by a chlorotic yellow halo.",
        "general_management": "Prune and dispose of infected lower leaves. Ensure wide crop spacing to promote air circulation. Water at the soil level to minimize leaf wetness.",
        "prevention": "Practice crop rotation of at least 2-3 years away from solanaceous crops. Apply organic mulches to stop soil-splashing fungal spores.",
        "source": "Cornell University Vegetable Pathology / Penn State Extension",
        "source_url": "https://extension.psu.edu/early-blight-of-tomato",
    },
    {
        "model_class_name": "Tomato___Late_blight",
        "plant_name": "Tomato",
        "disease_name": "Late Blight",
        "display_name": "Tomato Late Blight",
        "is_healthy": False,
        "information_available": True,
        "description": "Late blight is caused by the oomycete Phytophthora infestans. It is highly aggressive in cool, humid, and rainy conditions.",
        "symptoms": "Irregular, water-soaked, dark lesions on leaves and stems. Under high humidity, a delicate white fungal-like growth appears on the undersides of leaves.",
        "general_management": "Remove and immediately destroy severely diseased plants. Avoid overhead sprinkler irrigation. Facilitate rapid leaf drying.",
        "prevention": "Select certified disease-resistant cultivars. Monitor local weather blight warnings and ensure proper field drainage.",
        "source": "Cornell University Extension / USDA ARS",
        "source_url": "https://blogs.cornell.edu/livegpath/gallery/tomatoes/late-blight-on-tomatoes/",
    },
    {
        "model_class_name": "Tomato___Leaf_Mold",
        "plant_name": "Tomato",
        "disease_name": "Leaf Mold",
        "display_name": "Tomato Leaf Mold",
        "is_healthy": False,
        "information_available": True,
        "description": "Leaf mold is caused by Passalora fulva (formerly Cladosporium fulvum), common in greenhouses or sheltered high-humidity conditions.",
        "symptoms": "Pale green or yellowish spots on upper leaf surfaces that correspond to olive-green to grayish velvety mold on the underside.",
        "general_management": "Ventilate tunnels and greenhouses thoroughly to lower relative humidity below 85%. Space plants adequately.",
        "prevention": "Plant resistant cultivars. Keep foliage dry by using drip irrigation systems.",
        "source": "University of Massachusetts Extension / Ohio State University Extension",
        "source_url": "https://ohioline.osu.edu/factsheet/plpath-veg-48",
    },
    {
        "model_class_name": "Tomato___Septoria_leaf_spot",
        "plant_name": "Tomato",
        "disease_name": "Septoria Leaf Spot",
        "display_name": "Tomato Septoria Leaf Spot",
        "is_healthy": False,
        "information_available": True,
        "description": "Caused by Septoria lycopersici, this disease leads to progressive defoliation starting from bottom leaves.",
        "symptoms": "Numerous small, circular lesions with dark brown margins and sunken grayish or tan centers containing tiny black pycnidia (fruiting bodies).",
        "general_management": "Remove lower infected foliage. Avoid splashing soil during irrigation. Clear crop debris post-harvest.",
        "prevention": "Rotate away from tomatoes, potatoes, and eggplants for two or more seasons. Use clean mulch around plant bases.",
        "source": "Missouri Botanical Garden / University of Minnesota Extension",
        "source_url": "https://extension.umn.edu/diseases/septoria-leaf-spot-tomato",
    },
    {
        "model_class_name": "Tomato___Spider_mites Two-spotted_spider_mite",
        "plant_name": "Tomato",
        "disease_name": "Two-Spotted Spider Mite",
        "display_name": "Tomato Two-Spotted Spider Mite Damage",
        "is_healthy": False,
        "information_available": True,
        "description": "Damage caused by Tetranychus urticae feeding on leaf mesophyll cells, common under hot, dry, dusty environmental conditions.",
        "symptoms": "Fine yellow or white stippling on upper leaf surfaces, progressing to bronze or yellow scorching; fine silken webbing evident on leaf undersides.",
        "general_management": "Overhead misting can dislodge mites and increase humidity; avoid broad-spectrum insecticides that destroy beneficial predatory mites (Phytoseiidae).",
        "prevention": "Release biological control agents like predatory mites (Phytoseiulus persimilis); maintain weed-free borders around plantings.",
        "source": "University of California Statewide IPM Program / Colorado State Extension",
        "source_url": "https://ipm.ucanr.edu/agriculture/tomato/spider-mites/",
    },
    {
        "model_class_name": "Tomato___Target_Spot",
        "plant_name": "Tomato",
        "disease_name": "Target Spot",
        "display_name": "Tomato Target Spot",
        "is_healthy": False,
        "information_available": True,
        "description": "Caused by the fungal pathogen Corynespora cassiicola. Affects leaves, stems, and fruit in warm, humid production zones.",
        "symptoms": "Small, pinpoint brown spots that enlarge into circular lesions with light brown centers, dark margins, and subtle concentric rings resembling early blight.",
        "general_management": "Improve canopy air circulation through suckering and proper plant spacing; destroy infected crop residue immediately following final harvest.",
        "prevention": "Practice crop rotation with non-host crops; avoid overhead irrigation and keep leaf wetness duration below critical thresholds.",
        "source": "University of Florida IFAS Extension / USDA ARS",
        "source_url": "https://edis.ifas.ufl.edu/publication/pp344",
    },
    {
        "model_class_name": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
        "plant_name": "Tomato",
        "disease_name": "Tomato Yellow Leaf Curl Virus",
        "display_name": "Tomato Yellow Leaf Curl Virus (TYLCV)",
        "is_healthy": False,
        "information_available": True,
        "description": "A viral disease transmitted by the silverleaf whitefly (Bemisia tabaci) that causes severe stunting and yield reduction.",
        "symptoms": "Upward curling and cupping of leaf margins, marked chlorosis (yellowing), reduced leaf size, and stunted bush-like plant habit.",
        "general_management": "Rogue out infected plants early to suppress vector transmission. Use physical exclusion row covers in seedling stages.",
        "prevention": "Deploy reflective silver mulches to deter whitefly vectors. Plant TYLCV-resistant or tolerant varieties.",
        "source": "University of Florida IFAS Extension / USDA APHIS",
        "source_url": "https://edis.ifas.ufl.edu/publication/in186",
    },
    {
        "model_class_name": "Tomato___Tomato_mosaic_virus",
        "plant_name": "Tomato",
        "disease_name": "Tomato Mosaic Virus",
        "display_name": "Tomato Mosaic Virus (ToMV)",
        "is_healthy": False,
        "information_available": True,
        "description": "A tobamovirus related to Tobacco mosaic virus (TMV). Extremely stable and easily mechanically transmitted on hands, tools, and plant-to-plant contact.",
        "symptoms": "Mottling with alternating light and dark green patches on leaves, leaf distortion (shoestring effect or fern-leafing), and general stunting of foliage.",
        "general_management": "Remove and destroy infected plants immediately; wash hands with soap or 20% non-fat milk solution before handling plants.",
        "prevention": "Plant certified virus-free seed or resistant cultivars (bearing the 'Tm-2' or 'Tm-2^2' resistance genes); disinfect stakes and pruning tools with 10% trisodium phosphate.",
        "source": "University of California Statewide IPM Program / University of Minnesota Extension",
        "source_url": "https://ipm.ucanr.edu/agriculture/tomato/tomato-mosaic-tobacco-mosaic/",
    },
    {
        "model_class_name": "Tomato___healthy",
        "plant_name": "Tomato",
        "disease_name": "Healthy",
        "display_name": "Tomato Healthy",
        "is_healthy": True,
        "information_available": True,
        "description": "The leaf foliage displays normal vigorous growth, uniform green pigmentation, and absence of identifiable pathogens or lesions.",
        "symptoms": "Turgid, evenly pigmented green leaves without chlorosis, necrosis, mottling, or structural deformation.",
        "general_management": "Maintain balanced macro- and micronutrient fertilization, consistent moisture, and routine scouting for early pest detection.",
        "prevention": "Adhere to good agricultural practices (GAP), adequate sunlight exposure, and clean cultivation practices.",
        "source": "University Agricultural Extension Good Agricultural Practices (GAP)",
        "source_url": None,
    },
]


def seed_disease_information(db: Session) -> int:
    """
    Idempotent, non-destructive seeder that ensures all 38 PlantVillage model classes
    are represented in the disease_information table.
    
    - If a record with matching model_class_name exists: updates any missing fields without creating duplicates.
    - If a legacy record exists with matching (plant_name, disease_name): backfills model_class_name and new metadata.
    - If no record exists: creates a new record.
    
    Safe to execute repeatedly.
    """
    inserted = 0
    updated = 0

    for data in DISEASE_SEED_DATA:
        m_class = data["model_class_name"]

        # 1. Search by model_class_name
        record = (
            db.query(DiseaseInformation)
            .filter(DiseaseInformation.model_class_name == m_class)
            .first()
        )

        # 2. Fallback search by plant_name and disease_name (for legacy records before Phase 11)
        if not record:
            record = (
                db.query(DiseaseInformation)
                .filter(
                    DiseaseInformation.plant_name == data["plant_name"],
                    DiseaseInformation.disease_name == data["disease_name"],
                )
                .first()
            )

        if record:
            # Update existing record with Phase 11 metadata if missing or outdated
            needs_update = False
            for key, val in data.items():
                current_val = getattr(record, key, None)
                if current_val != val:
                    setattr(record, key, val)
                    needs_update = True
            if needs_update:
                record.updated_at = utcnow()
                updated += 1

        else:
            # Insert brand new record
            entry = DiseaseInformation(**data)
            db.add(entry)
            inserted += 1

    if inserted > 0 or updated > 0:
        db.commit()
        logger.info(f"Seeding completed: {inserted} inserted, {updated} updated across {len(DISEASE_SEED_DATA)} classes.")

    return inserted + updated


if __name__ == "__main__":
    from app.db.database import SessionLocal, init_db
    init_db()
    with SessionLocal() as session:
        count = seed_disease_information(session)
        print(f"Disease information seeding complete. Modified: {count} records.")
