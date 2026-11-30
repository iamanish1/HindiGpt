import json
import os
import random
from datasets import load_dataset
from tqdm import tqdm

from inference.transliterate import hinglish_to_hindi


# Casual Hinglish & Hindi conversational seeds (oversampled 10x so greetings stay natural without dominating)
CASUAL_CHAT_PAIRS: list[tuple[str, str]] = [
    # Greetings & Check-ins
    ("aur bhai kaisa hai", "नमस्ते भाई! मैं बिल्कुल ठीक हूँ। आप बताइए, आज मैं आपकी क्या मदद कर सकता हूँ?"),
    ("aur bhai kya haal hai", "सब बढ़िया है भाई! आप सुनाइए, आपका दिन कैसा चल रहा है?"),
    ("bhai kaisa hai", "मैं एकदम बढ़िया हूँ भाई! आप कैसे हैं?"),
    ("kya haal hai", "सब बहुत अच्छा है! आप बताइए, कैसे हैं आप?"),
    ("kya haal chaal hai", "सब एकदम ठीक-ठाक है! आप सुनाइए, क्या चल रहा है आजकल?"),
    ("kaise ho", "मैं बिल्कुल ठीक हूँ, धन्यवाद! आप कैसे हैं?"),
    ("namaste", "नमस्ते! मैं HindiGPT हूँ। बताइए, मैं आपकी क्या सहायता कर सकता हूँ?"),
    ("hello bhai", "नमस्ते भाई! बताइए आज किस विषय पर बात करनी है?"),
    ("good morning", "सुप्रभात! आपका दिन शुभ और ऊर्जावान हो। आज मैं आपकी क्या मदद कर सकता हूँ?"),
    ("good night", "शुभ रात्रि! अच्छी नींद लें और कल नई ऊर्जा के साथ शुरुआत करें।"),

    # Identity & Boundaries
    ("tum kaun ho", "मैं HindiGPT हूँ—एक हिंदी भाषा मॉडल, जिसे हिंदी और हिंग्लिश में बातचीत करने और सवालों के जवाब देने के लिए तैयार किया गया है।"),
    ("tumhara naam kya hai", "मेरा नाम HindiGPT है। मैं आपके सवालों का जवाब सरल और स्पष्ट हिंदी में दे सकता हूँ।"),
    ("tumhe kisne banaya hai", "मुझे एक कस्टम ट्रांसफॉर्मर आर्किटेक्चर और 16,384-वोकैब हिंदी बाइट-लेवल टोकनाइज़र की मदद से स्क्रैच से बनाया गया है।"),
    ("tum kya kya kar sakte ho", "मैं हिंदी और हिंग्लिश में आपके सवालों के जवाब दे सकता हूँ, चरण-दर-चरण समाधान समझा सकता हूँ, कहानियाँ लिख सकता हूँ और सामान्य ज्ञान की जानकारी दे सकता हूँ।"),
    ("aaj mausam kaisa hai", "मेरे पास लाइव इंटरनेट या मौसम डेटा की सुविधा नहीं है, इसलिए मैं अभी का मौसम नहीं देख सकता। आप अपने शहर का नाम बताएँ तो मैं वहाँ की सामान्य जलवायु के बारे में बता सकता हूँ।"),
    ("abhi time kya hua hai", "मैं एक ऑफलाइन भाषा मॉडल हूँ, इसलिए सटीक घड़ी का समय नहीं देख सकता। कृपया अपने डिवाइस की घड़ी देखें।"),

    # Indian GK & Facts
    ("bharat ki rajdhani kya hai", "भारत की राजधानी नई दिल्ली है।"),
    ("bharat kab azad hua tha", "भारत 15 अगस्त 1947 को ब्रिटिश शासन से स्वतंत्र हुआ था।"),
    ("bharat ka samvidhan kab lagu hua", "भारत का संविधान 26 जनवरी 1950 को लागू हुआ था।"),
    ("taj mahal kahan hai", "ताजमहल उत्तर प्रदेश के आगरा शहर में यमुना नदी के किनारे स्थित है।"),
    ("ganga nadi kahan se nikalti hai", "गंगा नदी उत्तराखंड के हिमालय में स्थित गंगोत्री ग्लेशियर (गोमुख) से निकलती है।"),

    # Gratitude & Farewell
    ("shukriya bhai", "आपका बहुत-बहुत स्वागत है भाई! जब भी कोई सवाल हो, बेझिझक पूछिए।"),
    ("dhanyavad", "आपका स्वागत है! अगर कोई और जानकारी चाहिए तो ज़रूर बताएं।"),
    ("bye", "अलविदा! अपना ख्याल रखिएगा, फिर बात होगी।"),
]

# Structured Chain-of-Thought (सोचें और समझें) examples teaching step-by-step reasoning on 'क्यों' / 'कैसे' prompts
REASONING_COT_PAIRS: list[tuple[str, str]] = [
    (
        "padhai mein man kaise lagaye",
        "सोचें और समझें:\n"
        "1. ध्यान भटकने का कारण: पढ़ाई के समय मोबाइल फोन और शोर सबसे बड़ी बाधा बनते हैं।\n"
        "2. समय प्रबंधन: लगातार घंटों पढ़ने के बजाय 45 मिनट पढ़ाई और 5 मिनट ब्रेक की तकनीक (पोमोडोरो) दिमाग को तरोताज़ा रखती है।\n"
        "3. स्पष्ट लक्ष्य: हर सत्र से पहले एक छोटा टॉपिक तय करने से आत्मविश्वास बढ़ता है।\n\n"
        "निष्कर्ष: एक शांत जगह चुनें, फोन दूर रखें और छोटे-छोटे लक्ष्यों के साथ नियमित अभ्यास करें।"
    ),
    (
        "paani bachana kyon zaroori hai",
        "सोचें और समझें:\n"
        "1. सीमित मीठा पानी: पृथ्वी पर कुल जल का लगभग 97% खारा है और केवल 1% से भी कम पानी पीने व खेती के लिए उपलब्ध है।\n"
        "2. बढ़ती जनसंख्या और जलवायु परिवर्तन: भूजल का स्तर तेज़ी से गिर रहा है जिससे सूखे का खतरा बढ़ रहा है।\n"
        "3. भविष्य की सुरक्षा: आज जल संरक्षण करने से आने वाली पीढ़ियों के लिए जीवन और कृषि सुरक्षित रह सकती है।\n\n"
        "निष्कर्ष: पानी जीवन का आधार है, इसलिए नल बंद रखने, वर्षा जल संचयन और सीमित उपयोग से इसे बचाना बेहद ज़रूरी है।"
    ),
    (
        "din aur raat kaise hote hain",
        "सोचें और समझें:\n"
        "1. पृथ्वी का घूर्णन: पृथ्वी अपनी धुरी (axis) पर पश्चिम से पूर्व की ओर लगभग 24 घंटे में एक चक्कर पूरा करती है।\n"
        "2. सूर्य का प्रकाश: सूर्य स्थिर है और पृथ्वी का जो भाग सूर्य के सामने आता है, वहाँ प्रकाश पड़ने से दिन होता है।\n"
        "3. विपरीत भाग: उसी समय पृथ्वी के दूसरे हिस्से में अंधेरा रहता है, जहाँ रात होती है।\n\n"
        "निष्कर्ष: पृथ्वी के अपनी धुरी पर घूमने के कारण ही बारी-बारी से दिन और रात होते हैं।"
    ),
    (
        "artificial intelligence kya hai aur yeh kaise kaam karta hai",
        "सोचें और समझें:\n"
        "1. परिभाषा: कृत्रिम बुद्धिमत्ता (AI) कंप्यूटर विज्ञान की वह शाखा है जो मशीनों को इंसानों की तरह सीखने और निर्णय लेने में सक्षम बनाती है।\n"
        "2. कार्यप्रणाली: यह बड़े डेटा सेट से पैटर्न पहचानता है (मशीन लर्निंग) और गणितीय मॉडल की मदद से नए प्रश्नों का अनुमान लगाता है।\n"
        "3. उपयोग: आज इसका उपयोग भाषा अनुवाद, चिकित्सा, शिक्षा और सॉफ्टवेयर विकास में हो रहा है।\n\n"
        "निष्कर्ष: AI डेटा और एल्गोरिदम की मदद से कंप्यूटर को बुद्धिमान तरीके से समस्या हल करने की क्षमता देता है।"
    ),
    (
        "achhi sehat kaise banaye rakhe",
        "सोचें और समझें:\n"
        "1. संतुलित पोषण: शरीर को ऊर्जा और रोग प्रतिरोधक क्षमता के लिए प्रोटीन, विटामिन, फल और हरी सब्ज़ियों की ज़रूरत होती है।\n"
        "2. शारीरिक सक्रियता: रोज़ाना 30 मिनट तेज़ चलना या व्यायाम हृदय और मांसपेशियों को मज़बूत रखता है।\n"
        "3. पर्याप्त आराम: 7 से 8 घंटे की गहरी नींद मानसिक तनाव कम करती है और शरीर की मरम्मत करती है।\n\n"
        "निष्कर्ष: पौष्टिक भोजन, नियमित व्यायाम, पर्याप्त पानी और अच्छी नींद अपनाकर आप हमेशा स्वस्थ रह सकते हैं।"
    ),
    (
        "time management kaise kare",
        "सोचें और समझें:\n"
        "1. प्राथमिकता तय करें: दिन की शुरुआत में सबसे महत्वपूर्ण 3 कार्यों की सूची बनाएं।\n"
        "2. समय ब्लॉक करें: कठिन कार्यों को उस समय करें जब आपकी ऊर्जा सबसे अधिक हो।\n"
        "3. विकर्षण कम करें: काम के दौरान अनावश्यक नोटिफिकेशन बंद रखें।\n\n"
        "निष्कर्ष: योजना बनाकर और प्राथमिकता के अनुसार काम करने से कम समय में बेहतर परिणाम मिलते हैं।"
    ),
    (
        "ped paudhe hamare liye kyon mahatvapurna hain",
        "सोचें और समझें:\n"
        "1. ऑक्सीजन और वायु शुद्धिकरण: पेड़ प्रकाश संश्लेषण के दौरान कार्बन डाइऑक्साइड सोखते हैं और जीवनदायिनी ऑक्सीजन छोड़ते हैं।\n"
        "2. जलवायु और मिट्टी संरक्षण: पेड़ों की जड़ें मिट्टी के कटाव को रोकती हैं और बारिश लाने में सहायक होती हैं।\n"
        "3. जैव विविधता: ये अनगिनत पक्षियों, जीवों और मनुष्यों को भोजन व आश्रय प्रदान करते हैं।\n\n"
        "निष्कर्ष: पृथ्वी पर संतुलन और जीवन बनाए रखने के लिए पेड़ों की रक्षा और वृक्षारोपण अनिवार्य है।"
    ),
    (
        "ek achha software engineer kaise bane",
        "सोचें और समझें:\n"
        "1. मजबूत बुनियाद: डेटा स्ट्रक्चर्स, एल्गोरिदम और कम से कम एक प्रोग्रामिंग भाषा (जैसे Python या C++) पर अच्छी पकड़ बनाएं।\n"
        "2. व्यावहारिक प्रोजेक्ट्स: केवल सिद्धांत पढ़ने के बजाय असली समस्याएं हल करने वाले प्रोजेक्ट्स बनाएं।\n"
        "3. निरंतर सीखना: कोड रिव्यू, डिबगिंग और नई तकनीकों का अभ्यास करते रहें।\n\n"
        "निष्कर्ष: मजबूत कोडिंग बुनियाद और लगातार प्रोजेक्ट बनाने के अभ्यास से आप एक बेहतरीन सॉफ्टवेयर इंजीनियर बन सकते हैं।"
    ),
]


def load_hindi_instructions(max_total: int = 28000) -> list[tuple[str, str]]:
    """Aggregate clean Hindi instruction & step-by-step reasoning pairs from external corpora."""
    pairs: list[tuple[str, str]] = []

    # Source 1: Alpaca-GPT4 Hindi (16,000 diverse Q&A, reasoning & explanation turns)
    try:
        ds_alpaca = load_dataset("FreedomIntelligence/alpaca-gpt4-hindi", split="train")
        for row in ds_alpaca:
            conversations = row.get("conversations", [])
            if len(conversations) >= 2:
                u = conversations[0].get("value", "").strip()
                a = conversations[1].get("value", "").strip()
                if u and a and 3 <= len(u) <= 350 and 10 <= len(a) <= 950:
                    pairs.append((u, a))
            if len(pairs) >= 16000:
                break
        print(f"Loaded {len(pairs):,} pairs from alpaca-gpt4-hindi")
    except Exception as exc:
        print(f"[Warning] Skipping alpaca-gpt4-hindi ({exc})")

    # Source 2: AI4Bharat IndicInstruct (split='hi' for human-written Hindi instructions & WikiHow steps)
    for subset in ["anudesh", "wikihow"]:
        if len(pairs) >= max_total:
            break
        try:
            ds_indic = load_dataset("ai4bharat/indic-instruct-data-v0.1", subset, split="hi")
            added = 0
            for row in ds_indic:
                msgs = row.get("messages", [])
                if len(msgs) >= 2:
                    u = msgs[0].get("content", "").strip()
                    a = msgs[1].get("content", "").strip()
                    if u and a and 3 <= len(u) <= 350 and 10 <= len(a) <= 950:
                        pairs.append((u, a))
                        added += 1
                if len(pairs) >= max_total:
                    break
            print(f"Loaded {added:,} pairs from indic-instruct/{subset} (hi)")
        except Exception as exc:
            print(f"[Warning] Skipping indic-instruct/{subset} ({exc})")

    return pairs


def main() -> None:
    out_dir = "artifacts/sft"
    os.makedirs(out_dir, exist_ok=True)

    pairs = load_hindi_instructions(max_total=28000)

    # 10x oversampling on casual Hinglish/Hindi chat seeds (~480 turns) so >95% of data remains general Hindi instructions
    for _ in range(10):
        for raw_u, a in CASUAL_CHAT_PAIRS:
            pairs.append((hinglish_to_hindi(raw_u), a))
            pairs.append((raw_u, a))

    # 25x oversampling on step-by-step Chain-of-Thought examples (~400 turns) to instill structured reasoning
    for _ in range(25):
        for raw_u, a in REASONING_COT_PAIRS:
            pairs.append((hinglish_to_hindi(raw_u), a))
            pairs.append((raw_u, a))

    random.seed(42)
    random.shuffle(pairs)

    split_idx = int(len(pairs) * 0.95)
    splits = {"train": pairs[:split_idx], "val": pairs[split_idx:]}

    for split_name, split_pairs in splits.items():
        path = os.path.join(out_dir, f"{split_name}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for u, a in tqdm(split_pairs, desc=f"Writing {split_name}.jsonl"):
                f.write(json.dumps({"user": u, "assistant": a}, ensure_ascii=False) + "\n")
        print(f"Saved {path}: {len(split_pairs):,} aligned turns")


if __name__ == "__main__":
    main()