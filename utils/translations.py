"""
Multilingual Translation Engine (i18n) for Plant Disease Detection Web App.
Supports English, Telugu (తెలుగు), Hindi (हिंदी), and Tamil (தமிழ்).
"""

import streamlit as st
from typing import Dict, Any

LANGUAGES = {
    "English": {"label": "🇬🇧 English", "code": "en"},
    "Telugu": {"label": "🇮🇳 తెలుగు (Telugu)", "code": "te"},
    "Hindi": {"label": "🇮🇳 हिंदी (Hindi)", "code": "hi"},
    "Tamil": {"label": "🇮🇳 தமிழ் (Tamil)", "code": "ta"}
}

TRANSLATIONS: Dict[str, Dict[str, str]] = {
    # Authentication & User Management
    "login_title": {
        "English": "User Login & Authentication",
        "Telugu": "యూజర్ లాగిన్ & ప్రామాణీకరణ",
        "Hindi": "उपयोगकर्ता लॉगिन एवं प्रमाणीकरण",
        "Tamil": "பயனர் உள்நுழைவு மற்றும் அங்கீகாரம்"
    },
    "login_subtitle": {
        "English": "Please log in to access crop disease detection, model training, and diagnostic history.",
        "Telugu": "పంట తెగుళ్ల గుర్తింపు, మోడల్ ట్రైనింగ్ మరియు రిపోర్ట్‌లను చూడటానికి దయచేసి లాగిన్ అవ్వండి.",
        "Hindi": "फसल रोग पहचान, मॉडल प्रशिक्षण और रिपोर्ट देखने के लिए कृपया लॉगिन करें।",
        "Tamil": "பயிர் நோய் கண்டறிதல் மற்றும் அறிக்கைகளைப் பார்க்க உள்நுழையவும்."
    },
    "tab_login": {
        "English": "🔑 Sign In",
        "Telugu": "🔑 లాగిన్ చేయండి",
        "Hindi": "🔑 लॉगिन करें",
        "Tamil": "🔑 உள்நுழைக"
    },
    "tab_register": {
        "English": "📝 Register New Account",
        "Telugu": "📝 కొత్త ఖాతాను సృష్టించండి",
        "Hindi": "📝 नया खाता बनाएं",
        "Tamil": "📝 புதிய கணக்கு"
    },
    "username": {
        "English": "Username",
        "Telugu": "యూజర్‌నేమ్",
        "Hindi": "उपयोगकर्ता नाम",
        "Tamil": "பயனர்பெயர்"
    },
    "password": {
        "English": "Password",
        "Telugu": "పాస్‌వర్డ్",
        "Hindi": "पासवर्ड",
        "Tamil": "கடவுச்சொல்"
    },
    "login_btn": {
        "English": "Sign In to Dashboard",
        "Telugu": "డాష్‌బోర్డ్‌లోకి లాగిన్ అవ్వండి",
        "Hindi": "डैशबोर्ड में लॉगिन करें",
        "Tamil": "உள்நுழைக"
    },
    "full_name": {
        "English": "Full Name",
        "Telugu": "పూర్తి పేరు",
        "Hindi": "पूरा नाम",
        "Tamil": "முழு பெயர்"
    },
    "email": {
        "English": "Email (Optional)",
        "Telugu": "ఈమెయిల్ (ఐచ్ఛికం)",
        "Hindi": "ईमेल (वैकल्पिक)",
        "Tamil": "மின்னஞ்சல்"
    },
    "role": {
        "English": "Account Role",
        "Telugu": "ఖాతా రకం",
        "Hindi": "उपयोगकर्ता भूमिका",
        "Tamil": "பயனர் வகை"
    },
    "register_btn": {
        "English": "Register & Sign In",
        "Telugu": "నమోదు చేసుకుని లాగిన్ అవ్వండి",
        "Hindi": "पंजीकरण करें और लॉगिन करें",
        "Tamil": "பதிவு செய்து உள்நுழைக"
    },
    "logout_btn": {
        "English": "Logout",
        "Telugu": "లాగౌట్",
        "Hindi": "लॉगआउट",
        "Tamil": "வெளியேறு"
    },
    "logged_in_as": {
        "English": "Logged in as",
        "Telugu": "లాగిన్ అయ్యారు:",
        "Hindi": "लॉगिन उपयोगकर्ता:",
        "Tamil": "உள்நுழைந்துள்ளீர்:"
    },
    "login_required_msg": {
        "English": "🔒 Access Restricted: Please sign in below to view this page.",
        "Telugu": "🔒 యాక్సెస్ పరిమితం: ఈ పేజీని వీక్షించడానికి దయచేసి లాగిన్ అవ్వండి.",
        "Hindi": "🔒 प्रवेश प्रतिबंधित: कृपया इस पृष्ठ को देखने के लिए लॉगिन करें।",
        "Tamil": "🔒 அனுமதி மறுக்கப்பட்டது: இந்த பக்கத்தைப் பார்க்க உள்நுழையவும்."
    },
    "demo_credentials": {
        "English": "Demo Test Accounts",
        "Telugu": "డెమో ఖాతాలు (టెస్టింగ్ కోసం)",
        "Hindi": "डेमो परीक्षण खाते",
        "Tamil": "மாதிரி கணக்குகள்"
    },

    # App General & Navigation
    "app_title": {
        "English": "Plant Disease Detection System",
        "Telugu": "మొక్కల వ్యాధి నిర్ధారణ వ్యవస్థ",
        "Hindi": "पौधों के रोग पहचान प्रणाली",
        "Tamil": "தாவர நோய் கண்டறிதல் அமைப்பு"
    },
    "app_subtitle": {
        "English": "An intelligent deep learning web platform powered by Convolutional Neural Networks (CNN) to detect crop diseases from leaf imagery and deliver instant treatment prescriptions.",
        "Telugu": "ఆకుల చిత్రాల నుండి పంట తెగుళ్లను గుర్తించి, తక్షణ నివారణ మందులను అందించే ఆర్టిఫిషియల్ ఇంటెలిజెన్స్ (CNN) ఆధారిత వెబ్ వేదిక.",
        "Hindi": "पत्तियों की छवियों से फसल रोगों का पता लगाने और तत्काल उपचार प्रदान करने के लिए सीएनएन (CNN) आधारित एआई वेब प्लेटफॉर्म।",
        "Tamil": "இலை படங்களிலிருந்து பயிர் நோய்களைக் கண்டறிந்து உடனடி சிகிச்சை முறைகளை வழங்கும் செயற்கை நுண்ணறிவு (CNN) தளம்."
    },
    "select_language": {
        "English": "Select Language",
        "Telugu": "భాషను ఎంచుకోండి",
        "Hindi": "भाषा चुनें",
        "Tamil": "மொழியைத் தேர்ந்தெடுக்கவும்"
    },
    "quick_diagnosis": {
        "English": "Quick Diagnosis",
        "Telugu": "త్వరిత వ్యాధి నిర్ధారణ",
        "Hindi": "त्वरित रोग पहचान",
        "Tamil": "விரைவான நோய் கண்டறிதல்"
    },
    "open_detection_portal": {
        "English": "👉 Open Disease Detection Portal",
        "Telugu": "👉 వ్యాధి నిర్ధారణ విభాగాన్ని తెరవండి",
        "Hindi": "👉 रोग पहचान पोर्टल खोलें",
        "Tamil": "👉 நோய் கண்டறிதல் போர்ட்டலைத் திறக்கவும்"
    },
    "inspect_metrics": {
        "English": "📊 Inspect Model Metrics & Confusion Matrix",
        "Telugu": "📊 మోడల్ ఖచ్చితత్వం & పనితీరును పరిశీలించండి",
        "Hindi": "📊 मॉडल मेट्रिक्स और प्रदर्शन देखें",
        "Tamil": "📊 மாதிரி செயல்திறனைக் காண்க"
    },
    "train_fine_tune": {
        "English": "⚙️ Train & Fine-Tune Model",
        "Telugu": "⚙️ కొత్త మోడల్‌ను శిక్షణ ఇవ్వండి (ట్రైనింగ్)",
        "Hindi": "⚙️ मॉडल को प्रशिक्षित करें (ट्रेनिंग)",
        "Tamil": "⚙️ மாதிரிக்கு பயிற்சி அளிக்கவும்"
    },
    "view_docs": {
        "English": "📖 View Technical Documentation & Methodology",
        "Telugu": "📖 ప్రాజెక్ట్ వివరాలు & రైతు మార్గదర్శకాలు",
        "Hindi": "📖 तकनीकी विवरण और किसान दिशानिर्देश",
        "Tamil": "📖 தொழில்நுட்ப வழிகாட்டி மற்றும் விவரங்கள்"
    },

    # KPIs & Metrics
    "model_accuracy": {
        "English": "Model Test Accuracy",
        "Telugu": "మోడల్ ఖచ్చితత్వం",
        "Hindi": "मॉडल की सटीकता",
        "Tamil": "மாதிரி துல்லியம்"
    },
    "classes_covered": {
        "English": "Disease & Healthy Classes",
        "Telugu": "మొత్తం తెగుళ్లు & ఆరోగ్యకర రకాలు",
        "Hindi": "कुल रोग एवं स्वस्थ श्रेणियां",
        "Tamil": "மொத்த நோய் மற்றும் ஆரோக்கிய வகைகள்"
    },
    "latency": {
        "English": "Inference Latency",
        "Telugu": "ఫలితం వచ్చే సమయం",
        "Hindi": "परिणाम आने का समय",
        "Tamil": "முடிவு நேரம்"
    },
    "actionable_remedies": {
        "English": "Actionable Remedies",
        "Telugu": "సేంద్రీయ & రసాయన నివారణలు",
        "Hindi": "जैविक एवं रासायनिक उपचार",
        "Tamil": "இயற்கை மற்றும் ரசாயன தீர்வுகள்"
    },

    # Detection Page
    "detection_title": {
        "English": "Real-Time Plant Disease Detection",
        "Telugu": "నిజ-సమయ పంట వ్యాధి నిర్ధారణ",
        "Hindi": "वास्तविक समय पौधा रोग पहचान",
        "Tamil": "நிகழ்நேர தாவர நோய் கண்டறிதல்"
    },
    "detection_desc": {
        "English": "Upload a leaf photo, take a picture with your camera, or select a sample image to diagnose crop health.",
        "Telugu": "పంట ఆకు ఫోటోను అప్‌లోడ్ చేయండి, కెమెరాతో తీయండి లేదా నమూనా చిత్రాన్ని ఎంచుకుని వ్యాధిని తనిఖీ చేయండి.",
        "Hindi": "पत्ती का फोटो अपलोड करें, कैमरे से फोटो लें या फसल के स्वास्थ्य की जांच के लिए नमूना चुनें।",
        "Tamil": "பயிர் ஆரோக்கியத்தை அறிய இலை புகைப்படத்தை பதிவேற்றவும், கேமராவில் படம் எடுக்கவும் அல்லது மாதிரியைத் தேர்ந்தெடுக்கவும்."
    },
    "tab_upload": {
        "English": "📁 Upload Leaf Image",
        "Telugu": "📁 ఆకు ఫోటోను అప్‌లోడ్ చేయండి",
        "Hindi": "📁 पत्ती की तस्वीर अपलोड करें",
        "Tamil": "📁 இலை படத்தை பதிவேற்றவும்"
    },
    "tab_camera": {
        "English": "📷 Live Camera Capture",
        "Telugu": "📷 లైవ్ కెమెరాతో ఫోటో తీయండి",
        "Hindi": "📷 कैमरे से फोटो लें",
        "Tamil": "📷 கேமரா மூலம் படம் எடுக்கவும்"
    },
    "tab_samples": {
        "English": "🧪 Test With Preloaded Samples",
        "Telugu": "🧪 సిద్ధంగా ఉన్న నమూనా ఆకులతో పరీక్షించండి",
        "Hindi": "🧪 तैयार नमूनों के साथ परीक्षण करें",
        "Tamil": "🧪 மாதிரி படங்களுடன் சோதிக்கவும்"
    },
    "choose_file": {
        "English": "Choose an image of a plant leaf (PNG, JPG, JPEG):",
        "Telugu": "మొక్క ఆకు చిత్రాన్ని ఎంచుకోండి (PNG, JPG, JPEG):",
        "Hindi": "पौधे की पत्ती की छवि चुनें (PNG, JPG, JPEG):",
        "Tamil": "தாவர இலையின் படத்தைத் தேர்ந்தெடுக்கவும் (PNG, JPG, JPEG):"
    },
    "camera_label": {
        "English": "Capture leaf image using camera:",
        "Telugu": "కెమెరా ఉపయోగించి ఆకు ఫోటో తీయండి:",
        "Hindi": "कैमरे का उपयोग करके पत्ती का फोटो लें:",
        "Tamil": "கேமராவைப் பயன்படுத்தி இலை படத்தை எடுக்கவும்:"
    },
    "sample_select_label": {
        "English": "Pick a sample crop leaf:",
        "Telugu": "పరీక్షించడానికి ఒక నమూనా ఆకును ఎంచుకోండి:",
        "Hindi": "परीक्षण के लिए एक नमूना पत्ती चुनें:",
        "Tamil": "சோதனைக்கு ஒரு மாதிரி இலையைத் தேர்ந்தெடுக்கவும்:"
    },
    "load_sample_btn": {
        "English": "Load Selected Sample Leaf",
        "Telugu": "ఎంచుకున్న నమూనా ఆకును లోడ్ చేయండి",
        "Hindi": "चुना हुआ पत्ता लोड करें",
        "Tamil": "தேர்ந்தெடுத்த மாதிரியை ஏற்றவும்"
    },

    # Diagnostic Output
    "diagnostic_analysis": {
        "English": "Diagnostic Analysis",
        "Telugu": "వ్యాధి నిర్ధారణ విశ్లేషణ",
        "Hindi": "रोग निदान एवं विश्लेषण",
        "Tamil": "நோய் கண்டறிதல் பகுப்பாய்வு"
    },
    "input_imagery": {
        "English": "Input Leaf Imagery",
        "Telugu": "ఇన్‌పుట్ ఆకు చిత్రం",
        "Hindi": "इनपुट पत्ती की छवि",
        "Tamil": "உள்ளீட்டு இலை படம்"
    },
    "crop_type": {
        "English": "Crop Type",
        "Telugu": "పంట రకం",
        "Hindi": "फसल का प्रकार",
        "Tamil": "பயிர் வகை"
    },
    "pathogen": {
        "English": "Pathogen",
        "Telugu": "తెగులు కారకం (సూక్ష్మజీవి)",
        "Hindi": "रोगज़नक़ (सूक्ष्मजीव)",
        "Tamil": "நோய்க்கிருமி"
    },
    "severity": {
        "English": "Severity Level",
        "Telugu": "తీవ్రత స్థాయి",
        "Hindi": "गंभीरता का स्तर",
        "Tamil": "தீவிர நிலை"
    },
    "confidence_score": {
        "English": "Diagnosis Confidence",
        "Telugu": "నిర్ధారణ ఖచ్చితత్వం",
        "Hindi": "निदान की सटीकता",
        "Tamil": "கண்டறிதல் நம்பிக்கை"
    },
    "healthy_crop": {
        "English": "Healthy Crop",
        "Telugu": "ఆరోగ్యకరమైన పంట",
        "Hindi": "स्वस्थ फसल",
        "Tamil": "ஆரோக்கியமான பயிர்"
    },
    "infected_crop": {
        "English": "Infected Crop",
        "Telugu": "తెగులు సోకిన పంట",
        "Hindi": "संक्रमित फसल",
        "Tamil": "பாதிக்கப்பட்ட பயிர்"
    },

    # Treatment Tabs
    "treatment_protocol": {
        "English": "Agronomic Treatment & Care Protocol",
        "Telugu": "వ్యవసాయ నివారణ & నిర్వహణ పద్ధతులు",
        "Hindi": "कृषि उपचार एवं देखभाल के उपाय",
        "Tamil": "விவசாய சிகிச்சை மற்றும் பராமரிப்பு முறைகள்"
    },
    "tab_organic": {
        "English": "🌿 Organic & Biological",
        "Telugu": "🌿 సేంద్రీయ & జీవ నియంత్రణ",
        "Hindi": "🌿 जैविक और प्राकृतिक उपचार",
        "Tamil": "🌿 இயற்கை மற்றும் உயிரியல் முறைகள்"
    },
    "tab_chemical": {
        "English": "🧪 Chemical & Fungicidal",
        "Telugu": "🧪 రసాయన & శిలీంద్ర సంహారిణి మందులు",
        "Hindi": "🧪 रासायनिक एवं कीटनाशक उपचार",
        "Tamil": "🧪 ரசாயன மற்றும் பூஞ்சைக்கொல்லி"
    },
    "tab_prevention": {
        "English": "🛡️ Cultural Prevention",
        "Telugu": "🛡️ ముందస్తు నివారణ చర్యలు",
        "Hindi": "🛡️ रोकथाम और सुरक्षा उपाय",
        "Tamil": "🛡️ பாதுகாப்பு மற்றும் தடுப்பு முறைகள்"
    },
    "download_report": {
        "English": "📥 Download Diagnostic Treatment Plan (.txt)",
        "Telugu": "📥 చికిత్సా నివేదికను డౌన్‌లోడ్ చేసుకోండి (.txt)",
        "Hindi": "📥 उपचार रिपोर्ट डाउनलोड करें (.txt)",
        "Tamil": "📥 சிகிச்சை அறிக்கையைப் பதிவிறக்கவும் (.txt)"
    },
    "history_title": {
        "English": "Recent Diagnostic History",
        "Telugu": "ఇటీవలి వ్యాధి నిర్ధారణ చరిత్ర",
        "Hindi": "हाल के निदान का इतिहास",
        "Tamil": "சமீபத்திய பரிசோதனை வரலாறு"
    },
    "clear_history": {
        "English": "🗑️ Clear Diagnostic History",
        "Telugu": "🗑️ చరిత్రను తొలగించండి",
        "Hindi": "🗑️ इतिहास साफ़ करें",
        "Tamil": "🗑️ வரலாற்றை அழிக்கவும்"
    },

    # Training Page
    "train_title": {
        "English": "CNN Model Training Studio",
        "Telugu": "CNN మోడల్ ట్రైనింగ్ స్టూడియో",
        "Hindi": "सीएनएन (CNN) मॉडल प्रशिक्षण स्टूडियो",
        "Tamil": "மாதிரி பயிற்சி அரங்கம்"
    },
    "start_training_btn": {
        "English": "🚀 Start Training Model",
        "Telugu": "🚀 మోడల్ ట్రైనింగ్ ప్రారంభించండి",
        "Hindi": "🚀 मॉडल ट्रेनिंग शुरू करें",
        "Tamil": "🚀 பயிற்சியைத் தொடங்கவும்"
    },
    "epochs_label": {
        "English": "Number of Epochs:",
        "Telugu": "రౌండ్ల సంఖ్య (Epochs):",
        "Hindi": "प्रशिक्षण चक्र (Epochs):",
        "Tamil": "சுற்றுகளின் எண்ணிக்கை (Epochs):"
    },
    "batch_size_label": {
        "English": "Batch Size:",
        "Telugu": "బ్యాచ్ సైజు:",
        "Hindi": "बैच आकार:",
        "Tamil": "தொகுதி அளவு:"
    },

    # Common Crop Names
    "crop_tomato": {
        "English": "Tomato",
        "Telugu": "టమోటా",
        "Hindi": "टमाटर",
        "Tamil": "தக்காளி"
    },
    "crop_potato": {
        "English": "Potato",
        "Telugu": "బంగాళాదుంప",
        "Hindi": "आलू",
        "Tamil": "உருளைக்கிழங்கு"
    },
    "crop_corn": {
        "English": "Corn (Maize)",
        "Telugu": "మొక్కజొన్న",
        "Hindi": "मक्का",
        "Tamil": "மக்காச்சோளம்"
    },
    "crop_pepper": {
        "English": "Bell Pepper",
        "Telugu": "క్యాప్సికమ్ / మిరప",
        "Hindi": "शिमला मिर्च",
        "Tamil": "குடைமிளகாய்"
    },
    "crop_apple": {
        "English": "Apple",
        "Telugu": "యాపిల్",
        "Hindi": "सेब",
        "Tamil": "ஆப்பிள்"
    },

    # Sidebar Navigation & Action Buttons
    "nav_dashboard": {
        "English": "Dashboard",
        "Telugu": "డాష్‌బోర్డ్ (ముఖపత్రం)",
        "Hindi": "डैशबोर्ड (मुख्य पृष्ठ)",
        "Tamil": "முகப்புப் பலகை"
    },
    "nav_home": {
        "English": "Home",
        "Telugu": "హోమ్ (పరిచయం)",
        "Hindi": "होम (परिचय)",
        "Tamil": "முகப்பு"
    },
    "nav_detect": {
        "English": "Disease Detection",
        "Telugu": "వ్యాధి గుర్తింపు",
        "Hindi": "रोग पहचान",
        "Tamil": "நோய் கண்டறிதல்"
    },
    "nav_perf": {
        "English": "Model Performance",
        "Telugu": "మోడల్ పనితీరు",
        "Hindi": "मॉडल प्रदर्शन",
        "Tamil": "மாதிரி செயல்திறன்"
    },
    "nav_about": {
        "English": "About Project",
        "Telugu": "ప్రాజెక్ట్ వివరాలు",
        "Hindi": "प्रोजेक्ट के बारे में",
        "Tamil": "திட்டம் பற்றி"
    },
    "nav_train": {
        "English": "Model Training",
        "Telugu": "మోడల్ శిక్షణ",
        "Hindi": "मॉडल प्रशिक्षण",
        "Tamil": "மாதிரி பயிற்சி"
    },
    "launch_detect_btn": {
        "English": "🚀 Launch Disease Detection Now",
        "Telugu": "🚀 వ్యాధి గుర్తింపును ఇప్పుడే ప్రారంభించండి",
        "Hindi": "🚀 अभी रोग पहचान शुरू करें",
        "Tamil": "🚀 நோய் கண்டறிதலை இப்போதே தொடங்கவும்"
    },
    "train_plant_leafs_btn": {
        "English": "🚀 Train Model on D:\\plant leafs",
        "Telugu": "🚀 D:\\plant leafs పై మోడల్ శిక్షణ ప్రారంభించండి",
        "Hindi": "🚀 D:\\plant leafs पर मॉडल प्रशिक्षण शुरू करें",
        "Tamil": "🚀 D:\\plant leafs-இல் மாதிரி பயிற்சியைத் தொடங்கவும்"
    },
    "train_local_btn": {
        "English": "🚀 Start Training Local Model",
        "Telugu": "🚀 లోకల్ మోడల్ శిక్షణ ప్రారంభించండి",
        "Hindi": "🚀 लोकल मॉडल प्रशिक्षण शुरू करें",
        "Tamil": "🚀 உள்ளூர் மாதிரி பயிற்சியைத் தொடங்கவும்"
    },
    "gen_demo_btn": {
        "English": "📥 Generate Local Starter Demo Dataset",
        "Telugu": "📥 లోకల్ డెమో డేటాసెట్ తయారు చేయండి",
        "Hindi": "📥 लोकल डेमो डेटासेट तैयार करें",
        "Tamil": "📥 உள்ளூர் டெமோ தரவுத்தொகுப்பை உருவாக்கவும்"
    }
}

# Translated Disease Names Dictionary
DISEASE_TRANSLATIONS = {
    "Tomato___Early_blight": {
        "Telugu": "టమోటా - ఎర్లీ బ్లైట్ (ముందస్తు ఆకు ఎండు తెగులు)",
        "Hindi": "टमाटर - अगेती झुलसा (Early Blight)",
        "Tamil": "தக்காளி - ஆரம்ப கருகல் நோய்"
    },
    "Tomato___Late_blight": {
        "Telugu": "టమోటా - లేట్ బ్లైట్ (ఆలస్యపు ఆకు మాడ తెగులు)",
        "Hindi": "टमाटर - पछेती झुलसा (Late Blight)",
        "Tamil": "தக்காளி - பிந்தைய கருகல் நோய்"
    },
    "Tomato___Bacterial_spot": {
        "Telugu": "టమోటా - బాక్టీరియల్ మచ్చ తెగులు",
        "Hindi": "टमाटर - जीवाणु धब्बा रोग",
        "Tamil": "தக்காளி - பாக்டீரியா புள்ளி நோய்"
    },
    "Tomato___Leaf_Mold": {
        "Telugu": "టమోటా - ఆకు బూజు తెగులు",
        "Hindi": "टमाटर - पत्ती फफूंद (Leaf Mold)",
        "Tamil": "தக்காளி - இலை பூஞ்சை நோய்"
    },
    "Tomato___Septoria_leaf_spot": {
        "Telugu": "టమోటా - సెప్టోరియా ఆకుమచ్చ తెగులు",
        "Hindi": "टमाटर - सेप्टोरिया पत्ती धब्बा",
        "Tamil": "தக்காளி - செப்டோரியா இலைப்புள்ளி"
    },
    "Tomato___Spider_mites_Two_spotted_spider_mite": {
        "Telugu": "టమోటా - ఎర్ర నల్లి / పురుగులు",
        "Hindi": "टमाटर - लाल मकड़ी कीट (Spider Mites)",
        "Tamil": "தக்காளி - செம்பேன் தாக்குதல்"
    },
    "Tomato___Target_Spot": {
        "Telugu": "టమోటా - టార్గెట్ స్పాట్ మచ్చ తెగులు",
        "Hindi": "टमाटर - टारगेट स्पॉट धब्बा",
        "Tamil": "தக்காளி - வளைய புள்ளி நோய்"
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "Telugu": "టమోటా - ఆకు ముడత వైరస్ (జెమిని వైరస్)",
        "Hindi": "टमाटर - पत्ती मरोड़ विषाणु (Leaf Curl)",
        "Tamil": "தக்காளி - இலை சுருள் நச்சுயிரி"
    },
    "Tomato___Tomato_mosaic_virus": {
        "Telugu": "టమోటా - మొజాయిక్ వైరస్ తెగులు",
        "Hindi": "टमाटर - मोज़ेक वायरस रोग",
        "Tamil": "தக்காளி - மொசைக் நச்சுயிரி"
    },
    "Tomato___healthy": {
        "Telugu": "టమోటా - ఆరోగ్యకరమైన ఆకు",
        "Hindi": "टमाटर - स्वस्थ हरी पत्ती",
        "Tamil": "தக்காளி - ஆரோக்கியமான இலை"
    },
    "Potato___Early_blight": {
        "Telugu": "బంగాళాదుంప - ముందస్తు మాడ తెగులు",
        "Hindi": "आलू - अगेती झुलसा",
        "Tamil": "உருளைக்கிழங்கு - ஆரம்ப கருகல்"
    },
    "Potato___Late_blight": {
        "Telugu": "బంగాళాదుంప - ఆలస్యపు ఆకు మాడ తెగులు",
        "Hindi": "आलू - पछेती झुलसा",
        "Tamil": "உருளைக்கிழங்கு - பிந்தைய கருகல்"
    },
    "Potato___healthy": {
        "Telugu": "బంగాళాదుంప - ఆరోగ్యకరమైన ఆకు",
        "Hindi": "आलू - स्वस्थ पत्ती",
        "Tamil": "உருளைக்கிழங்கு - ஆரோக்கியமான இலை"
    },
    "Corn_(maize)___Common_rust": {
        "Telugu": "మొక్కజొన్న - కుంకుమ తెగులు (తుప్పు తెగులు)",
        "Hindi": "मक्का - रतुआ / जंग रोग (Rust)",
        "Tamil": "மக்காச்சோளம் - துரு நோய்"
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "Telugu": "మొక్కజొన్న - ఆకు ఎండు తెగులు",
        "Hindi": "मक्का - उत्तरी पत्ती झुलसा",
        "Tamil": "மக்காச்சோளம் - இலை கருகல்"
    },
    "Corn_(maize)___healthy": {
        "Telugu": "మొక్కజొన్న - ఆరోగ్యకరమైన ఆకు",
        "Hindi": "मक्का - स्वस्थ पत्ती",
        "Tamil": "மக்காச்சோளம் - ஆரோக்கியமான இலை"
    },
    "Pepper__bell___Bacterial_spot": {
        "Telugu": "క్యాప్సికమ్ - బాక్టీరియల్ మచ్చ తెగులు",
        "Hindi": "शिमला मिर्च - जीवाणु धब्बा रोग",
        "Tamil": "குடைமிளகாய் - பாக்டீரியா புள்ளி"
    },
    "Pepper__bell___healthy": {
        "Telugu": "క్యాప్సికమ్ - ఆరోగ్యకరమైన ఆకు",
        "Hindi": "शिमला मिर्च - स्वस्थ पत्ती",
        "Tamil": "குடைமிளகாய் - ஆரோக்கியமான இலை"
    },
    "Apple___Cedar_apple_rust": {
        "Telugu": "యాపిల్ - తుప్పు తెగులు (రస్ట్)",
        "Hindi": "सेब - जंग रोग (Rust)",
        "Tamil": "ஆப்பிள் - துரு நோய்"
    },
    "Apple___Apple_scab": {
        "Telugu": "యాపిల్ - స్కాబ్ మచ్చ తెగులు",
        "Hindi": "सेब - स्कैब रोग",
        "Tamil": "ஆப்பிள் - செதில் நோய்"
    },
    "Apple___Black_rot": {
        "Telugu": "యాపిల్ - నల్ల కుళ్లు తెగులు",
        "Hindi": "सेब - ब्लैक रॉट (काला सड़न)",
        "Tamil": "ஆப்பிள் - கருப்பு அழுகல்"
    },
    "Apple___healthy": {
        "Telugu": "యాపిల్ - ఆరోగ్యకరమైన ఆకు",
        "Hindi": "सेब - स्वस्थ पत्ती",
        "Tamil": "ஆப்பிள் - ஆரோக்கியமான இலை"
    },
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "Telugu": "ద్రాక్ష - ఆకు మాడు తెగులు (ఇసారియోప్సిస్ లీఫ్ స్పాట్)",
        "Hindi": "अंगूर - पत्ती झुलसा रोग (Isariopsis Leaf Spot)",
        "Tamil": "திராட்சை - இலைக்கருகல் நோய்"
    },
    "Grape___Black_rot": {
        "Telugu": "ద్రాక్ష - నల్ల కుళ్లు తెగులు (బ్లాక్ రాట్)",
        "Hindi": "अंगूर - काला सड़न रोग (Black Rot)",
        "Tamil": "திராட்சை - கருப்பு அழுகல் நோய்"
    },
    "Grape___Esca_(Black_Measles)": {
        "Telugu": "ద్రాక్ష - ఎస్కా మచ్చ తెగులు (బ్లాక్ మీజిల్స్)",
        "Hindi": "अंगूर - एस्का / ब्लैक मीजल्स",
        "Tamil": "திராட்சை - எஸ்கா தட்டம்மை நோய்"
    },
    "Grape___healthy": {
        "Telugu": "ద్రాక్ష - ఆరోగ్యకరమైన ఆకు",
        "Hindi": "अंगूर - स्वस्थ पत्ती",
        "Tamil": "திராட்சை - ஆரோக்கியமான இலை"
    },
    "Orange___Haunglongbing_(Citrus_greening)": {
        "Telugu": "నారింజ - సిట్రస్ గ్రీనింగ్ (హ్వాంగ్‌లాంగ్‌బింగ్)",
        "Hindi": "संतरा - सिट्रस ग्रीनिंग रोग (HLB)",
        "Tamil": "ஆரஞ்சு - எலுமிச்சை பச்சை நோய் (HLB)"
    },
    "Peach___Bacterial_spot": {
        "Telugu": "పీచ్ - బాక్టీరియల్ మచ్చ తెగులు",
        "Hindi": "आड़ू - जीवाणु धब्बा रोग",
        "Tamil": "பீச் - பாக்டீரியா புள்ளி நோய்"
    },
    "Peach___healthy": {
        "Telugu": "పీచ్ - ఆరోగ్యకరమైన ఆకు",
        "Hindi": "आड़ू - स्वस्थ पत्ती",
        "Tamil": "பீச் - ஆரோக்கியமான இலை"
    },
    "Cherry_(including_sour)___Powdery_mildew": {
        "Telugu": "చెర్రీ - బూడిద తెగులు (పౌడరీ మిల్డో)",
        "Hindi": "चेरी - चूर्णिल आसिता (Powdery Mildew)",
        "Tamil": "செர்ரி - சாம்பல் நோய்"
    },
    "Cherry_(including_sour)___healthy": {
        "Telugu": "చెర్రీ - ఆరోగ్యకరమైన ఆకు",
        "Hindi": "चेरी - स्वस्थ पत्ती",
        "Tamil": "செர்ரி - ஆரோக்கியமான இலை"
    },
    "Strawberry___Leaf_scorch": {
        "Telugu": "స్ట్రాబెర్రీ - ఆకు మాడు తెగులు (లీఫ్ స్కార్చ్)",
        "Hindi": "स्ट्रॉबेरी - पत्ती झुलसा रोग",
        "Tamil": "ஸ்ட்ராபெரி - இலை கருகல் நோய்"
    },
    "Strawberry___healthy": {
        "Telugu": "స్ట్రాబెర్రీ - ఆరోగ్యకరమైన ఆకు",
        "Hindi": "स्ट्रॉबेरी - स्वस्थ पत्ती",
        "Tamil": "ஸ்ட்ராபெரி - ஆரோக்கியமான இலை"
    },
    "Squash___Powdery_mildew": {
        "Telugu": "గుమ్మడి - బూడిద తెగులు (పౌడరీ మిల్డో)",
        "Hindi": "कद्दू - चूर्णिल आसिता (Powdery Mildew)",
        "Tamil": "சுரைக்காய் - சாம்பல் நோய்"
    },
    "Blueberry___healthy": {
        "Telugu": "బ్లూబెర్రీ - ఆరోగ్యకరమైన ఆకు",
        "Hindi": "ब्लूबेरी - स्वस्थ पत्ती",
        "Tamil": "புளூபெர்ரி - ஆரோக்கியமான இலை"
    },
    "Raspberry___healthy": {
        "Telugu": "రాస్ప్‌బెర్రీ - ఆరోగ్యకరమైన ఆకు",
        "Hindi": "रसभरी - स्वस्थ पत्ती",
        "Tamil": "ராஸ்பெர்ரி - ஆரோக்கியமான இலை"
    },
    "Soybean___healthy": {
        "Telugu": "సోయాబీన్ - ఆరోగ్యకరమైన ఆకు",
        "Hindi": "सोयाबीन - स्वस्थ पत्ती",
        "Tamil": "சோயாபீன் - ஆரோக்கியமான இலை"
    },
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "Telugu": "మొక్కజొన్న - సర్కోస్పోరా గ్రే లీఫ్ స్పాట్",
        "Hindi": "मक्का - धूसर पत्ती धब्बा (Gray Leaf Spot)",
        "Tamil": "மக்காச்சோளம் - சாம்பல் இலை புள்ளி"
    },
    "Corn_(maize)___Common_rust_": {
        "Telugu": "మొక్కజొన్న - కుంకుమ తెగులు (తుప్పు తెగులు)",
        "Hindi": "मक्का - रतुआ / जंग रोग (Rust)",
        "Tamil": "மக்காச்சோளம் - துரு நோய்"
    },
    "Pepper,_bell___Bacterial_spot": {
        "Telugu": "క్యాప్సికమ్ - బాక్టీరియల్ మచ్చ తెగులు",
        "Hindi": "शिमला मिर्च - जीवाणु धब्बा रोग",
        "Tamil": "குடைமிளகாய் - பாக்டீரியா புள்ளி"
    },
    "Pepper,_bell___healthy": {
        "Telugu": "క్యాప్సికమ్ - ఆరోగ్యకరమైన ఆకు",
        "Hindi": "शिमला मिर्च - स्वस्थ पत्ती",
        "Tamil": "குடைமிளகாய் - ஆரோக்கியமான இலை"
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "Telugu": "టమోటా - ఎర్ర నల్లి / పురుగులు",
        "Hindi": "टमाटर - लाल मकड़ी कीट (Spider Mites)",
        "Tamil": "தக்காளி - செம்பேன் தாக்குதல்"
    }
}

def get_current_language() -> str:
    """Returns the currently active language in session state (default: English)."""
    if "language" not in st.session_state:
        st.session_state["language"] = "English"
    return st.session_state["language"]

def t(key: str) -> str:
    """Translate a UI text key based on the currently selected language."""
    lang = get_current_language()
    if key in TRANSLATIONS:
        return TRANSLATIONS[key].get(lang, TRANSLATIONS[key].get("English", key))
    return key

def _clean_key(k: str) -> str:
    import re
    return re.sub(r"[^a-zA-Z0-9]", "", str(k)).lower()

def translate_disease_name(class_key: str, default_name: str) -> str:
    """Return localized disease name if available."""
    lang = get_current_language()
    if lang == "English":
        return default_name
    if class_key in DISEASE_TRANSLATIONS and lang in DISEASE_TRANSLATIONS[class_key]:
        return DISEASE_TRANSLATIONS[class_key][lang]
    
    # Normalized search
    ck_norm = _clean_key(class_key)
    for k, trans in DISEASE_TRANSLATIONS.items():
        if _clean_key(k) == ck_norm and lang in trans:
            return trans[lang]
    return default_name

def render_sidebar_nav():
    """Renders localized sidebar navigation links matching the active language."""
    with st.sidebar:
        st.page_link("app.py", label=t("nav_dashboard"), icon="🌱")
        st.page_link("pages/1_Home.py", label=t("nav_home"), icon="🏠")
        st.page_link("pages/2_Disease_Detection.py", label=t("nav_detect"), icon="🔬")
        st.page_link("pages/3_Model_Performance.py", label=t("nav_perf"), icon="📈")
        st.page_link("pages/4_About_Project.py", label=t("nav_about"), icon="📖")
        st.page_link("pages/5_Model_Training.py", label=t("nav_train"), icon="⚙️")
        st.divider()

def render_language_bar():
    """
    Renders dedicated separate buttons for each supported language:
    English, Telugu (తెలుగు), Hindi (हिंदी), and Tamil (தமிழ்).
    """
    if st.session_state.get("authenticated", False):
        render_sidebar_nav()
    cur_lang = get_current_language()
    st.markdown("<p style='font-weight:700; color:#047857; margin-bottom:0.3rem;'>🌐 Select Language / భాషను ఎంచుకోండి / भाषा चुनें / மொழியைத் தேர்ந்தெடுக்கவும்:</p>", unsafe_allow_html=True)
    
    col1, col2, col3, col4, _ = st.columns([1.2, 1.4, 1.3, 1.3, 2.5])
    with col1:
        if st.button("🇬🇧 English", key="top_lang_en", use_container_width=True, type="primary" if cur_lang == "English" else "secondary"):
            st.session_state["language"] = "English"
            st.rerun()
    with col2:
        if st.button("🇮🇳 తెలుగు", key="top_lang_te", use_container_width=True, type="primary" if cur_lang == "Telugu" else "secondary"):
            st.session_state["language"] = "Telugu"
            st.rerun()
    with col3:
        if st.button("🇮🇳 हिंदी", key="top_lang_hi", use_container_width=True, type="primary" if cur_lang == "Hindi" else "secondary"):
            st.session_state["language"] = "Hindi"
            st.rerun()
    with col4:
        if st.button("🇮🇳 தமிழ்", key="top_lang_ta", use_container_width=True, type="primary" if cur_lang == "Tamil" else "secondary"):
            st.session_state["language"] = "Tamil"
            st.rerun()
    st.write("")

def render_language_selector(sidebar: bool = True):
    """
    Renders a dedicated, prominent Language Selector widget.
    Can be placed in the sidebar or top banner.
    """
    container = st.sidebar if sidebar else st
    current_lang = get_current_language()

    lang_keys = list(LANGUAGES.keys())
    lang_labels = [LANGUAGES[k]["label"] for k in lang_keys]
    
    current_index = lang_keys.index(current_lang) if current_lang in lang_keys else 0

    container.markdown("### 🌐 " + t("select_language"))
    selected_label = container.selectbox(
        label=t("select_language"),
        options=lang_labels,
        index=current_index,
        label_visibility="collapsed",
        key="lang_selector_widget"
    )

    # Find chosen language key
    for k, v in LANGUAGES.items():
        if v["label"] == selected_label:
            if st.session_state.get("language") != k:
                st.session_state["language"] = k
                st.rerun()
            break
