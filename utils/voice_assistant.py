"""
Multilingual Voice Assistant for Plant Disease Diagnosis.
Provides speech generation in Telugu (తెలుగు), Hindi (हिंदी), Tamil (தமிழ்), and English
using browser-native Web Speech API with visual waveform feedback.
"""

import json
import streamlit as st
import streamlit.components.v1 as components
from typing import Dict, Any

from utils.translations import DISEASE_TRANSLATIONS

# Comprehensive Crop names across Telugu, Hindi, and Tamil
CROP_NAMES_TE = {
    "Tomato": "టమోటా",
    "Potato": "బంగాళాదుంప",
    "Corn (Maize)": "మొక్కజొన్న",
    "Corn": "మొక్కజొన్న",
    "Bell Pepper": "మిరప",
    "Pepper": "మిరప",
    "Apple": "యాపిల్",
    "Grape": "ద్రాక్ష",
    "Orange": "నారింజ",
    "Peach": "పీచ్",
    "Cherry": "చెర్రీ",
    "Strawberry": "స్ట్రాబెర్రీ",
    "Squash": "గుమ్మడి",
    "Soybean": "సోయాబీన్",
    "Blueberry": "బ్లూబెర్రీ",
    "Raspberry": "రాస్ప్‌బెర్రీ"
}

CROP_NAMES_HI = {
    "Tomato": "टमाटर",
    "Potato": "आलू",
    "Corn (Maize)": "मक्का",
    "Corn": "मक्का",
    "Bell Pepper": "शिमला मिर्च",
    "Pepper": "शिमला मिर्च",
    "Apple": "सेब",
    "Grape": "अंगूर",
    "Orange": "संतरा",
    "Peach": "आड़ू",
    "Cherry": "चेरी",
    "Strawberry": "स्ट्रॉबेरी",
    "Squash": "कद्दू",
    "Soybean": "सोयाबीन",
    "Blueberry": "ब्लूबेरी",
    "Raspberry": "रसभरी"
}

CROP_NAMES_TA = {
    "Tomato": "தக்காளி",
    "Potato": "உருளைக்கிழங்கு",
    "Corn (Maize)": "மக்காச்சோளம்",
    "Corn": "மக்காச்சோளம்",
    "Bell Pepper": "குடைமிளகாய்",
    "Pepper": "குடைமிளகாய்",
    "Apple": "ஆப்பிள்",
    "Grape": "திராட்சை",
    "Orange": "ஆரஞ்சு",
    "Peach": "பீச்",
    "Cherry": "செர்ரி",
    "Strawberry": "ஸ்ட்ராபெரி",
    "Squash": "சுரைக்காய்",
    "Soybean": "சோயாபீன்",
    "Blueberry": "புளூபெர்ரி",
    "Raspberry": "ராஸ்பெர்ரி"
}

SEVERITY_TE = {
    "None": "ఏమీ లేదు",
    "Low": "తక్కువ",
    "Moderate": "మధ్యస్థం",
    "Moderate to High": "మధ్యస్థం నుండి ఎక్కువ",
    "High": "ఎక్కువ",
    "Critical / Severe": "తీవ్రమైనది"
}

SEVERITY_HI = {
    "None": "कोई नहीं",
    "Low": "कम",
    "Moderate": "मध्यम",
    "Moderate to High": "मध्यम से अधिक",
    "High": "अधिक",
    "Critical / Severe": "अत्यंत गंभीर"
}

SEVERITY_TA = {
    "None": "இல்லை",
    "Low": "குறைவு",
    "Moderate": "நடுத்தரம்",
    "Moderate to High": "நடுத்தரம் முதல் அதிகம்",
    "High": "அதிகம்",
    "Critical / Severe": "மிகவும் கடுமையானது"
}

def generate_voice_scripts(result: Dict[str, Any]) -> Dict[str, str]:
    """
    Build fluent spoken scripts in English, Telugu, Hindi, and Tamil for the diagnosed plant leaf.
    """
    crop_en = result.get("crop", "plant")
    disease_en = result.get("disease_name", "Unknown condition")
    conf_pct = result.get("confidence_pct", "95%")
    conf_num = int(float(result.get("confidence", 0.95)) * 100)
    severity_en = result.get("severity", "Moderate")
    is_healthy = result.get("is_healthy", False)
    class_key = result.get("class_name", "")

    # Localized crop names
    crop_te = CROP_NAMES_TE.get(crop_en, crop_en)
    crop_hi = CROP_NAMES_HI.get(crop_en, crop_en)
    crop_ta = CROP_NAMES_TA.get(crop_en, crop_en)

    # Localized disease names with resilient lookup
    import re
    def _lookup_disease(lang_name: str, fallback: str) -> str:
        if class_key in DISEASE_TRANSLATIONS and lang_name in DISEASE_TRANSLATIONS[class_key]:
            return DISEASE_TRANSLATIONS[class_key][lang_name]
        k_norm = re.sub(r"[^a-zA-Z0-9]", "", str(class_key)).lower()
        for k, trans in DISEASE_TRANSLATIONS.items():
            if re.sub(r"[^a-zA-Z0-9]", "", str(k)).lower() == k_norm and lang_name in trans:
                return trans[lang_name]
        return fallback

    disease_te = _lookup_disease("Telugu", f"{crop_te} {disease_en}")
    disease_hi = _lookup_disease("Hindi", f"{crop_hi} {disease_en}")
    disease_ta = _lookup_disease("Tamil", f"{crop_ta} {disease_en}")

    # Localized severities
    severity_te = SEVERITY_TE.get(severity_en, severity_en)
    severity_hi = SEVERITY_HI.get(severity_en, severity_en)
    severity_ta = SEVERITY_TA.get(severity_en, severity_en)

    # Organic & Chemical summaries
    org_list = result.get("organic_treatment", [])
    chem_list = result.get("chemical_treatment", [])

    org_en = org_list[0] if org_list else "Apply bio-fungicides."
    chem_en = chem_list[0] if chem_list else "Consult local agricultural extension for recommended spray."

    if is_healthy:
        # English
        script_en = (
            f"Hello farmer. Great news! Your {crop_en} leaf has been analyzed and confirmed completely healthy "
            f"with {conf_num} percent confidence. No pathogen or infection was detected. "
            f"Continue your regular watering schedule and balanced crop nutrition."
        )
        # Telugu
        script_te = (
            f"రైతు సోదరులారా నమస్కారం. శుభవార్త! మీ {crop_te} ఆకు సంపూర్ణ ఆరోగ్యంగా ఉన్నట్లు "
            f"{conf_num} శాతం ఖచ్చితత్వంతో నిర్ధారించబడింది. ఎటువంటి తెగులు లేదా ఫంగస్ లక్షణాలు కనిపించలేదు. "
            f"సక్రమమైన నీటి యాజమాన్యం మరియు పోషకాలను యథావిధిగా కొనసాగించండి."
        )
        # Hindi
        script_hi = (
            f"किसान भाइयों नमस्कार। खुशखबरी! आपकी {crop_hi} की पत्ती पूरी तरह से स्वस्थ है। "
            f"{conf_num} प्रतिशत सटीकता के साथ किसी भी रोग का कोई लक्षण नहीं पाया गया है। "
            f"नियमित सिंचाई और उचित पोषण का क्रम जारी रखें।"
        )
        # Tamil
        script_ta = (
            f"விவசாய பெருமக்களே வணக்கம். மகிழ்ச்சியான செய்தி! உங்கள் {crop_ta} இலை முற்றிலும் ஆரோக்கியமாக இருப்பது "
            f"{conf_num} சதவீத துல்லியத்துடன் உறுதி செய்யப்பட்டுள்ளது. பூஞ்சை அல்லது நோய்க்கிருமி தாக்குதல் எதுவும் இல்லை. "
            f"வழக்கமான நீர் மேலாண்மை மற்றும் உரமிடுதலைத் தொடரவும்."
        )
    else:
        # English
        script_en = (
            f"Attention farmer. Diagnostic analysis confirms that your {crop_en} plant is infected with {disease_en} "
            f"with {conf_num} percent confidence. The infection severity is {severity_en}. "
            f"Immediate action: {org_en}. For chemical control, apply {chem_en}. "
            f"Avoid overhead sprinkler watering to prevent spores from spreading."
        )
        # Telugu
        script_te = (
            f"రైతు సోదరులారా శ్రద్ధగా వినండి. మీ {crop_te} పంటకు {disease_te} తెగులు సోకినట్లు "
            f"{conf_num} శాతం ఖచ్చితత్వంతో నిర్ధారించబడింది. ఈ తెగులు తీవ్రత {severity_te}గా ఉంది. "
            f"తక్షణ నివారణగా: తెగులు సోకిన ఆకులను తుంచి వేయండి. వేప నూనె లేదా కాపర్ హైడ్రాక్సైడ్ మరియు మాంకోజెబ్ మందును పిచికారీ చేయండి. "
            f"ఆకులపై నీరు పడకుండా డ్రిప్ పద్ధతిని వాడండి."
        )
        # Hindi
        script_hi = (
            f"किसान भाइयों ध्यान दें। आपकी {crop_hi} की फसल में {disease_hi} रोग की पुष्टि "
            f"{conf_num} प्रतिशत सटीकता के साथ हुई है। इस रोग की गंभीरता {severity_hi} है। "
            f"तुरंत उपचार के लिए: संक्रमित पत्तियों को हटा दें। जैविक नियंत्रण हेतु नीम का तेल अथवा रासायनिक नियंत्रण के लिए कॉपर या मैंकोजेब का छिड़काव करें। "
            f"पौधों पर ऊपर से पानी छिड़कने से बचें ताकि रोग फैले नहीं।"
        )
        # Tamil
        script_ta = (
            f"விவசாய பெருமக்களே கவனியுங்கள். உங்கள் {crop_ta} பயிரில் {disease_ta} நோய் தாக்கியிருப்பது "
            f"{conf_num} சதவீத துல்லியத்துடன் உறுதி செய்யப்பட்டுள்ளது. இந்த நோயின் தீவிரம் {severity_ta} ஆகும். "
            f"உடனடி பாதுகாப்பு நடவடிக்கை: பாதிக்கப்பட்ட இலைகளை உடனே அகற்றி அழிக்கவும். இயற்கை முறையில் வேப்பெண்ணெய் அல்லது ரசாயன முறையில் பரிந்துரைக்கப்பட்ட பூஞ்சைக்கொல்லியை தெளிக்கவும். "
            f"இலைகளின் மேல் தண்ணீர் தேங்காமல் சொட்டு நீர் பாசனத்தை பயன்படுத்தவும்."
        )

    return {
        "en": script_en,
        "te": script_te,
        "hi": script_hi,
        "ta": script_ta
    }

def render_voice_assistant_component(result: Dict[str, Any]):
    """
    Renders the interactive Voice Assistant panel with 4 separate language voice buttons:
    Telugu, Hindi, Tamil, and English.
    Uses browser SpeechSynthesis API with zero server latency.
    """
    scripts = generate_voice_scripts(result)
    scripts_json = json.dumps(scripts)

    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8">
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", sans-serif;
            margin: 0;
            padding: 8px 0;
            background: transparent;
        }}
        .voice-card {{
            background: linear-gradient(135deg, #064e3b 0%, #065f46 50%, #047857 100%);
            border-radius: 16px;
            padding: 16px 20px;
            color: #ffffff;
            box-shadow: 0 10px 25px -5px rgba(6, 78, 59, 0.3);
            border: 1px solid rgba(255, 255, 255, 0.15);
        }}
        .voice-header {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 12px;
        }}
        .voice-title {{
            font-size: 1.15rem;
            font-weight: 700;
            display: flex;
            align-items: center;
            gap: 10px;
        }}
        .pulse-icon {{
            display: inline-block;
            width: 12px;
            height: 12px;
            background-color: #10b981;
            border-radius: 50%;
            box-shadow: 0 0 0 rgba(16, 185, 129, 0.4);
            animation: pulse 1.8s infinite;
        }}
        @keyframes pulse {{
            0% {{ box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7); }}
            70% {{ box-shadow: 0 0 0 10px rgba(16, 185, 129, 0); }}
            100% {{ box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }}
        }}
        .btn-group {{
            display: grid;
            grid-template-columns: repeat(4, 1fr) auto;
            gap: 8px;
            margin-bottom: 12px;
        }}
        @media (max-width: 650px) {{
            .btn-group {{
                grid-template-columns: repeat(2, 1fr);
            }}
        }}
        .voice-btn {{
            background: #ffffff;
            color: #064e3b;
            border: none;
            padding: 9px 12px;
            border-radius: 10px;
            font-size: 0.9rem;
            font-weight: 700;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 6px;
            transition: all 0.2s ease;
            box-shadow: 0 2px 4px rgba(0,0,0,0.15);
            white-space: nowrap;
        }}
        .voice-btn:hover {{
            background: #ecfdf5;
            transform: translateY(-2px);
            box-shadow: 0 4px 8px rgba(0,0,0,0.2);
        }}
        .voice-btn.active {{
            background: #10b981;
            color: #ffffff;
            box-shadow: 0 0 12px rgba(16, 185, 129, 0.6);
        }}
        .stop-btn {{
            background: #ef4444;
            color: white;
            border: none;
            padding: 9px 14px;
            border-radius: 10px;
            font-size: 0.9rem;
            font-weight: 700;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 6px;
            transition: all 0.2s;
            white-space: nowrap;
        }}
        .stop-btn:hover {{
            background: #dc2626;
        }}
        .speech-display {{
            background: rgba(0, 0, 0, 0.25);
            border-radius: 10px;
            padding: 12px 16px;
            font-size: 0.88rem;
            line-height: 1.5;
            color: #e6fffa;
            border-left: 4px solid #10b981;
            min-height: 48px;
        }}
        .status-badge {{
            font-size: 0.78rem;
            padding: 3px 10px;
            background: rgba(255, 255, 255, 0.2);
            border-radius: 20px;
            font-weight: 600;
        }}
        /* Sound waves animation */
        .sound-wave {{
            display: none;
            align-items: center;
            gap: 3px;
            height: 16px;
        }}
        .sound-wave.playing {{
            display: inline-flex;
        }}
        .bar {{
            width: 3px;
            height: 100%;
            background-color: #34d399;
            border-radius: 2px;
            animation: bounce 0.8s ease-in-out infinite alternate;
        }}
        .bar:nth-child(2) {{ animation-delay: 0.2s; }}
        .bar:nth-child(3) {{ animation-delay: 0.4s; }}
        .bar:nth-child(4) {{ animation-delay: 0.1s; }}
        @keyframes bounce {{
            0% {{ height: 4px; }}
            100% {{ height: 16px; }}
        }}
    </style>
    </head>
    <body>
    <div class="voice-card">
        <div class="voice-header">
            <div class="voice-title">
                <span class="pulse-icon"></span>
                🎙️ AI Agricultural Voice Assistant
                <div class="sound-wave" id="wave">
                    <span class="bar"></span>
                    <span class="bar"></span>
                    <span class="bar"></span>
                    <span class="bar"></span>
                </div>
            </div>
            <span class="status-badge" id="status-text">Click a language to listen</span>
        </div>

        <div class="btn-group">
            <button class="voice-btn" id="btn-te" onclick="playVoice('te')">
                🔊 తెలుగు (Telugu)
            </button>
            <button class="voice-btn" id="btn-hi" onclick="playVoice('hi')">
                🔊 हिंदी (Hindi)
            </button>
            <button class="voice-btn" id="btn-ta" onclick="playVoice('ta')">
                🔊 தமிழ் (Tamil)
            </button>
            <button class="voice-btn" id="btn-en" onclick="playVoice('en')">
                🔊 English (Voice)
            </button>
            <button class="stop-btn" onclick="stopVoice()">
                ⏹️ Stop
            </button>
        </div>

        <div class="speech-display" id="transcript-box">
            👉 <em>Click any button above to have the assistant speak the diagnosis and remedies aloud in Telugu, Hindi, Tamil, or English.</em>
        </div>
    </div>

    <script>
        const scripts = {scripts_json};
        let currentUtterance = null;

        function playVoice(langKey) {{
            if (!('speechSynthesis' in window)) {{
                alert('Speech synthesis is not supported in this browser. Please use Chrome, Edge, or Firefox.');
                return;
            }}

            // Stop any ongoing speech
            window.speechSynthesis.cancel();
            resetButtons();

            const text = scripts[langKey];
            if (!text) return;

            // Highlight active button
            const activeBtn = document.getElementById('btn-' + langKey);
            if (activeBtn) activeBtn.classList.add('active');

            // Update transcript display
            document.getElementById('transcript-box').innerHTML = text;
            document.getElementById('wave').classList.add('playing');

            let langCode = 'en-US';
            let statusLabel = 'Speaking English...';
            if (langKey === 'te') {{
                langCode = 'te-IN';
                statusLabel = 'తెలుగులో మాట్లాడుతోంది...';
            }} else if (langKey === 'hi') {{
                langCode = 'hi-IN';
                statusLabel = 'हिंदी में बोल रहा है...';
            }} else if (langKey === 'ta') {{
                langCode = 'ta-IN';
                statusLabel = 'தமிழில் பேசுகிறது...';
            }}

            document.getElementById('status-text').innerText = statusLabel;

            // Find matching voice if available (prefer local offline voice when offline or as fallback)
            const voices = window.speechSynthesis.getVoices();
            const langPrefix = langCode.substring(0, 2).toLowerCase();
            const langMatches = voices.filter(v => 
                v.lang.toLowerCase() === langCode.toLowerCase() || 
                v.lang.toLowerCase().startsWith(langPrefix)
            );
            const localLangVoice = langMatches.find(v => v.localService);
            const cloudLangVoice = langMatches.find(v => !v.localService);
            const localEnglishVoice = voices.find(v => v.localService && v.lang.toLowerCase().startsWith('en'));

            const speakWithVoice = (voiceObj, spokenText, spokenLang, isFallback) => {{
                const utt = new SpeechSynthesisUtterance(spokenText);
                utt.lang = spokenLang;
                utt.rate = 0.93;
                utt.pitch = 1.0;
                if (voiceObj) {{
                    utt.voice = voiceObj;
                }}

                utt.onend = function() {{
                    resetButtons();
                    document.getElementById('status-text').innerText = isFallback
                        ? 'Offline: Played English audio (install ' + langCode + ' Speech Pack for native voice)'
                        : 'Playback Finished';
                    document.getElementById('wave').classList.remove('playing');
                }};

                utt.onerror = function(event) {{
                    console.error('Speech synthesis error:', event);
                    // If cloud voice failed offline, retry with local offline voice
                    if (!isFallback && localLangVoice && voiceObj !== localLangVoice) {{
                        speakWithVoice(localLangVoice, text, langCode, false);
                        return;
                    }}
                    if (!isFallback && langKey !== 'en' && localEnglishVoice && scripts['en']) {{
                        document.getElementById('status-text').innerText = 'No offline ' + langCode + ' voice; speaking English...';
                        speakWithVoice(localEnglishVoice, scripts['en'], 'en-US', true);
                        return;
                    }}
                    resetButtons();
                    document.getElementById('status-text').innerText = 'Offline voice unavailable for ' + langCode;
                    document.getElementById('wave').classList.remove('playing');
                }};

                currentUtterance = utt;
                window.speechSynthesis.speak(utt);
            }};

            if (!navigator.onLine) {{
                if (localLangVoice) {{
                    speakWithVoice(localLangVoice, text, langCode, false);
                }} else if (langKey !== 'en' && localEnglishVoice && scripts['en']) {{
                    document.getElementById('status-text').innerText = 'No offline ' + langCode + ' voice; speaking English...';
                    speakWithVoice(localEnglishVoice, scripts['en'], 'en-US', true);
                }} else {{
                    speakWithVoice(langMatches[0] || null, text, langCode, false);
                }}
            }} else {{
                speakWithVoice(cloudLangVoice || localLangVoice || null, text, langCode, false);
            }}
        }}

        function stopVoice() {{
            if ('speechSynthesis' in window) {{
                window.speechSynthesis.cancel();
            }}
            resetButtons();
            document.getElementById('status-text').innerText = 'Audio Stopped';
            document.getElementById('wave').classList.remove('playing');
        }}

        function resetButtons() {{
            document.querySelectorAll('.voice-btn').forEach(btn => btn.classList.remove('active'));
        }}

        // Preload voices
        if ('speechSynthesis' in window) {{
            window.speechSynthesis.onvoiceschanged = function() {{
                window.speechSynthesis.getVoices();
            }};
        }}
    </script>
    </body>
    </html>
    """

    components.html(html_code, height=215)
