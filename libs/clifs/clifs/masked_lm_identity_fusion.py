# This module computes four scores:
#   1. Identity→Target score: identity words replacing target words.
#   2. Target→Identity score: target words replacing identity words.
#   3. Fusion Proximity Score: The harmonic mean of the two directional scores.
#   4. Kin Fusion (Kin→Target) score: kin words replacing target words.

# The core idea is to mask first-person singular pronouns (I, me, my, mine, myself)
# and first-person plural pronouns (we, us, our, ours, ourselves) in text and use a
# masked language model to compute how likely each set fills in for the other,
# capturing the degree to which a speaker fuses their individual identity with a
# collective. Supports multiple languages via PRONOUNS_BY_LANGUAGE.

# Equations:
#   - Directional score:
#       score_{x→y} = (1/M_y) * sum_{m=1}^{M_y} sum_{w_v in V_x} (P(w_v | context_m))^alpha 
  
#   - Fusion proximity score (harmonic mean):
#       f_{(I,T)} = (2 * S_{I→T} * S_{T→I}) / (S_{I→T} + S_{T→I})

#  - Kin Fusion score:
#       K_f = score_{K→T}

import torch
import spacy
from clifs import vri_codes_lite_clifs as vri_codes
import gensim.downloader as api

# add fusion words (e.g. kin and shared blood) from vri_codes
KIN_IF_WORDS = vri_codes.fusion

KIN_IF_ARE_EXPANDED = False

# Target seed words used by the Kin Fusion score (expanded lazily via gensim)
TARGET_SEED_WORDS = {"team", "class", "club", "society", "squad", "gang", "band", "crew"}
TARGETS = set(TARGET_SEED_WORDS)
TARGETS_ARE_EXPANDED = False

# ---------------------------------------------------------------------------
# Multilingual first-person pronoun dictionaries
#   Each entry maps a BCP-47 language tag to a tuple:
#     (identity_words, collective_pronouns)
#   where identity_words  = first-person SINGULAR pronouns  (I / me / my …)
#         collective_pronouns = first-person PLURAL pronouns (we / us / our …)
# ---------------------------------------------------------------------------
PRONOUNS_BY_LANGUAGE = {
    "en": (
        {"i", "me", "my", "mine", "myself"},
        {"we", "us", "our", "ours", "ourselves"},
    ),
    "es": (
        {"yo", "me", "mi", "mío", "mía", "míos", "mías", "mí mismo", "mí misma"},
        {"nosotros", "nosotras", "nos", "nuestro", "nuestra", "nuestros", "nuestras",
         "nosotros mismos", "nosotras mismas"},
    ),
    "fr": (
        {"je", "me", "moi", "mon", "ma", "mes", "moi-même"},
        {"nous", "notre", "nos", "nous-mêmes"},
    ),
    "de": (
        {"ich", "mir", "mich", "mein", "meine", "meiner", "meinem", "meines", "meinen",
         "ich selbst", "mir selbst"},
        {"wir", "uns", "unser", "unsere", "unserer", "unserem", "unseres", "unseren",
         "uns selbst", "wir selbst"},
    ),
    "it": (
        {"io", "mi", "me", "mio", "mia", "miei", "mie", "me stesso", "me stessa"},
        {"noi", "ci", "nostro", "nostra", "nostri", "nostre", "noi stessi", "noi stesse"},
    ),
    "pt": (
        {"eu", "me", "mim", "meu", "minha", "meus", "minhas", "eu mesmo", "eu mesma"},
        {"nós", "nos", "nosso", "nossa", "nossos", "nossas", "nós mesmos", "nós mesmas"},
    ),
    "ru": (
        {"я", "меня", "мне", "мной", "мою", "мой", "моя", "моё", "мои"},
        {"мы", "нас", "нам", "нами", "наш", "наша", "наше", "наши"},
    ),
    "zh": (
        {"我", "我的", "我自己"},
        {"我们", "我们的", "咱们", "咱们的"},
    ),
    "ja": (
        {"私", "僕", "俺", "自分", "私の", "僕の", "俺の", "私自身", "自分自身"},
        {"私たち", "僕たち", "我々", "私たちの", "僕たちの", "我々の", "我々自身"},
    ),
    "ko": (
        {"나", "나의", "제", "저", "저의", "내", "나 자신"},
        {"우리", "우리의", "우리들", "우리 자신"},
    ),
    "ar": (
        {"أنا", "إياي", "لي", "نفسي"},
        {"نحن", "إيانا", "لنا", "أنفسنا"},
    ),
    "hi": (
        {"मैं", "मुझे", "मुझको", "मेरा", "मेरी", "मेरे", "खुद", "स्वयं"},
        {"हम", "हमें", "हमको", "हमारा", "हमारी", "हमारे", "हम खुद", "हम स्वयं"},
    ),
    "bn": (
        {"আমি", "আমাকে", "আমার", "নিজে"},
        {"আমরা", "আমাদের", "আমাদেরকে"},
    ),
    "ur": (
        {"میں", "مجھے", "مجھکو", "میرا", "میری", "میرے", "خود"},
        {"ہم", "ہمیں", "ہمکو", "ہمارا", "ہماری", "ہمارے", "ہم خود"},
    ),
    "tr": (
        {"ben", "beni", "bana", "benim", "kendim"},
        {"biz", "bizi", "bize", "bizim", "kendimiz"},
    ),
    "sv": (
        {"jag", "mig", "min", "mitt", "mina", "mig själv"},
        {"vi", "oss", "vår", "vårt", "våra", "oss själva"},
    ),
    "nl": (
        {"ik", "mij", "me", "mijn", "mezelf", "ikzelf"},
        {"wij", "we", "ons", "onze", "onszelf"},
    ),
    "pl": (
        {"ja", "mnie", "mi", "mój", "moja", "moje", "moich", "moim", "siebie", "sobą"},
        {"my", "nas", "nam", "nasz", "nasza", "nasze", "naszych", "naszym"},
    ),
    "cs": (
        {"já", "mě", "mi", "mně", "můj", "moje", "moji", "mým", "sebe", "sebou"},
        {"my", "nás", "nám", "náš", "naše", "naši", "naším"},
    ),
    "fi": (
        {"minä", "minun", "minua", "minulle", "minulla", "minusta", "itseni"},
        {"me", "meidän", "meitä", "meille", "meillä", "meistä", "itsemme"},
    ),
    "el": (
        {"εγώ", "εμένα", "μένα", "μου", "εμού", "εαυτό μου"},
        {"εμείς", "εμάς", "μας", "εαυτό μας"},
    ),
    "he": (
        {"אני", "אותי", "לי", "שלי", "עצמי"},
        {"אנחנו", "אותנו", "לנו", "שלנו", "עצמנו"},
    ),
    "vi": (
        {"tôi", "mình", "ta", "tao", "tớ", "của tôi"},
        {"chúng tôi", "chúng ta", "chúng mình", "của chúng tôi"},
    ),
    "th": (
        {"ฉัน", "ผม", "ตัวฉัน", "ของฉัน"},
        {"พวกเรา", "เรา", "ของพวกเรา"},
    ),
    "ms": (
        {"saya", "aku", "diri sendiri"},
        {"kami", "kita", "kita semua"},
    ),
    "id": (
        {"saya", "aku", "diri sendiri", "saya sendiri"},
        {"kami", "kita", "kita semua"},
    ),
    "tl": (
        {"ako", "akin", "ko", "sarili ko"},
        {"kami", "tayo", "aming", "namin", "nating", "ating"},
    ),
    "fa": (
        {"من", "مرا", "به من", "مال من", "خودم"},
        {"ما", "ما را", "به ما", "مال ما", "خودمان"},
    ),
    "uk": (
        {"я", "мене", "мені", "мою", "мій", "моя", "моє", "мої"},
        {"ми", "нас", "нам", "нами", "наш", "наша", "наше", "наші"},
    ),
    "hu": (
        {"én", "engem", "nekem", "az enyém", "magam", "magamat"},
        {"mi", "minket", "bennünket", "nekünk", "a mienk", "magunk", "magunkat"},
    ),
    "ro": (
        {"eu", "mine", "mie", "îmi", "meu", "mea", "mei", "mele", "eu însumi", "eu însămi"},
        {"noi", "nouă", "ne", "nostru", "noastră", "noștri", "noastre",
         "noi înșine"},
    ),
    "bg": (
        {"аз", "мене", "мен", "ми", "мой", "моя", "мое", "мои"},
        {"ние", "нас", "ни", "нам", "наш", "наша", "наше", "наши"},
    ),
    "da": (
        {"jeg", "mig", "min", "mit", "mine", "mig selv"},
        {"vi", "os", "vores", "vor", "vort", "os selv"},
    ),
    "no": (
        {"jeg", "meg", "min", "mi", "mitt", "mine", "meg selv"},
        {"vi", "oss", "vår", "vårt", "våre", "oss selv"},
    ),
    "et": (
        {"mina", "ma", "mind", "mulle", "minus", "minu", "mina ise"},
        {"meie", "me", "meid", "meile", "meis", "meie ise"},
    ),
    "sk": (
        {"ja", "mňa", "ma", "mne", "mi", "môj", "moja", "moje", "seba", "sebou"},
        {"my", "nás", "nám", "náš", "naša", "naše", "naším"},
    ),
    "lt": (
        {"aš", "manęs", "man", "mane", "mano", "pats", "pati", "savęs"},
        {"mes", "mūsų", "mums", "mus", "patys", "pačios"},
    ),
    "lv": (
        {"es", "manis", "man", "mani", "mans", "mana", "pats", "pati"},
        {"mēs", "mūsu", "mums", "mūs"},
    ),
    "sl": (
        {"jaz", "mene", "me", "meni", "mi", "moj", "moja", "moje", "moji"},
        {"mi", "nas", "nam", "naš", "naša", "naše", "naši"},
    ),
    "hr": (
        {"ja", "mene", "me", "meni", "mi", "moj", "moja", "moje", "moji"},
        {"mi", "nas", "nam", "naš", "naša", "naše", "naši"},
    ),
    "sr": (
        {"ја", "мене", "мени", "ми", "мој", "моја", "моје", "моји"},
        {"ми", "нас", "нам", "наш", "наша", "наше", "наши"},
    ),
    "mk": (
        {"јас", "мене", "ме", "мојот", "мојата", "моето", "моите"},
        {"ние", "нас", "ни", "нашиот", "нашата", "нашето", "нашите"},
    ),
    "ga": (
        {"mé", "mé féin", "mo", "dom", "liom"},
        {"muid", "sinn", "muid féin", "sinn féin", "ár"},
    ),
    "is": (
        {"ég", "mig", "mér", "mín", "sjálfur", "sjálf"},
        {"við", "okkur", "okkar"},
    ),
    "mt": (
        {"jien", "jiena", "lili", "tiegħi", "innifsي"},
        {"aħna", "lilna", "tagħna", "nfusna"},
    ),
    "cy": (
        {"fi", "i", "mi", "fy", "fy hun", "fy hunan", "myfi"},
        {"ni", "ein", "ni ein hunain", "nyni"},
    ),
    "sq": (
        {"unë", "mua", "im", "ime", "imi"},
        {"ne", "neve", "tonë"},
    ),
    "bs": (
        {"ja", "mene", "me", "meni", "mi", "moj", "moja", "moje"},
        {"mi", "nas", "nam", "naš", "naša", "naše", "naši"},
    ),
    "az": (
        {"mən", "mənə", "məni", "mənim", "özüm", "özümü"},
        {"biz", "bizə", "bizi", "bizim", "özümüz", "özümüzü"},
    ),
    "kk": (
        {"мен", "маған", "мені", "менің", "өзім", "өзімді"},
        {"біз", "бізге", "бізді", "біздің", "өзіміз", "өзімізді"},
    ),
    "uz": (
        {"men", "menga", "meni", "mening", "o'zim", "o'zimni"},
        {"biz", "bizga", "bizni", "bizning", "o'zimiz", "o'zimizni"},
    ),
    "hy": (
        {"ես", "ինձ", "իմ", "ինքս"},
        {"մենք", "մեզ", "մեր", "մենք ինքներս"},
    ),
    "ka": (
        {"მე", "ჩემ", "ჩემი", "ჩემთვის", "თავად"},
        {"ჩვენ", "ჩვენი", "ჩვენთვის", "თავად ჩვენ"},
    ),
    "sw": (
        {"mimi", "mwenyewe", "kwangu"},
        {"sisi", "wenyewe", "kwetu"},
    ),
    "xh": (
        {"ndim", "ndiyo"},
        {"thina"},
    ),
    "zu": (
        {"mina"},
        {"thina"},
    ),
    "af": (
        {"ek", "my", "myself", "aan my"},
        {"ons", "onsself", "aan ons"},
    ),
    "ca": (
        {"jo", "em", "me", "mi", "meu", "meva", "meus", "meves",
         "jo mateix", "jo mateixa"},
        {"nosaltres", "ens", "nos", "nostre", "nostra", "nostres",
         "nosaltres mateixos", "nosaltres mateixes"},
    ),
    "gl": (
        {"eu", "me", "min", "meu", "miña", "meus", "miñas", "eu mesmo", "eu mesma"},
        {"nós", "nos", "noso", "nosa", "nosos", "nosas", "nós mesmos", "nós mesmas"},
    ),
    "zh-Hant": (
        {"我", "我的", "我自己"},
        {"我們", "我們的", "咱們", "咱們的"},
    ),
    "su": (
        {"abdi", "kuring", "sim abdi", "simkuring"},
        {"urang", "urang sadaya"},
    ),
}


def get_pronouns_for_language(lang="en"):
    """Return (identity_words, collective_pronouns) for the given BCP-47 language tag.

    Falls back to English if the language is not found in PRONOUNS_BY_LANGUAGE.
    """
    return PRONOUNS_BY_LANGUAGE.get(lang, PRONOUNS_BY_LANGUAGE["en"])


def _load_spacy_model(nlp_model):
    """Try to load a named spaCy model; fall back to a blank one on failure."""
    try:
        return spacy.load(nlp_model)
    except OSError:
        lang_code = nlp_model.split("_")[0]
        try:
            return spacy.blank(lang_code)
        except Exception:
            return spacy.blank("xx")


def load_model_nlp_and_tokenizer(model_name='bert-base-multilingual-cased',
                                 nlp_model='xx_sent_ud_sm', device='cpu'):
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    model = AutoModelForMaskedLM.from_pretrained(model_name).to(device)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    nlp = _load_spacy_model(nlp_model)
    return model, tokenizer, nlp

def mask_entities(text, base_words, nlp, entity_labels=None):
    """
    Masks tokens in the given text based on entity detection and/or a list of base words.

    Parameters:
      text (str): The input text.
      base_words (list): List of words (case-insensitive) to mask if found in the text.
      nlp: A spaCy language model for NER.
      entity_labels (list): (Optional) List of spaCy entity labels to mask (e.g., ["ORG", "NORP", "GPE"]).

    Returns:
      str: The text with target words replaced by the mask token.
    """
    mask_token="[MASK]"
    doc = nlp(text)
    masked_text = text
    # Mask tokens detected by NER with matching entity labels.
    if entity_labels:
        for ent in doc.ents:
            if ent.label_ in entity_labels:
                masked_text = masked_text.replace(ent.text, mask_token)
    # Mask additional tokens if they appear in the base_words list.
    for token in doc:
        if token.text.lower() in [w.lower() for w in base_words]:
            masked_text = masked_text.replace(token.text, mask_token)
    return masked_text
  
def compute_score(masked_text, candidate_words, model, tokenizer, device, alpha=0.5):
    """
    Computes a score based on exponentiated probabilities of candidate words
    for each masked token.

    Equation:
        score_{x→y} = (1/M_y) * sum_{m=1}^{M_y} sum_{w_v in V_x} (P(w_v | context_m))^alpha 
    """
    inputs = tokenizer(masked_text, return_tensors="pt").to(device)
    mask_token_id = tokenizer.mask_token_id
    mask_positions = (inputs.input_ids == mask_token_id).nonzero(as_tuple=True)[1]
    if mask_positions.numel() == 0:
        return 0.0
    
    with torch.no_grad():
        outputs = model(**inputs)
    predictions = torch.softmax(outputs.logits, dim=-1)

    total_sum = 0.0
    for pos in mask_positions:
        token_probs = predictions[0, pos, :]
        inner_sum = 0.0
        for word in candidate_words:
            word_id = tokenizer.convert_tokens_to_ids(word)
            prob = token_probs[word_id].item()
            inner_sum += prob ** alpha
        total_sum += inner_sum

    M = len(mask_positions)
    if M == 0 or total_sum == 0.0:
        return 0.0
    avg_sum = total_sum / M
    score = avg_sum
    return score

  
def set_targets(target_base_words, threshold=0.8, topn=1000):
    """
    Expands the list of target_base_words by retrieving words from the gensim_model's vocabulary
    that have a cosine similarity >= threshold with any of the base words.
    
    Parameters:
      target_base_words (set): The initial set of target-related base words.
      threshold (float): The cosine similarity threshold to consider a word similar.
      topn (int): Maximum number of similar words to retrieve for each base word.
    
    Returns:
      A set of words containing the original seed words and any candidate words with similarity >= threshold.
    """
    global TARGETS, TARGETS_ARE_EXPANDED
    gensim_model = api.load("glove-wiki-gigaword-100")
    expanded_targets = set(target_base_words)
    expanded_targets = expanded_targets.union(TARGETS)
    
    for base in target_base_words:
        try:
            similar_words = gensim_model.most_similar(base, topn=topn)
        except KeyError:
            continue
        
        for word, sim in similar_words:
            if sim >= threshold:
                expanded_targets.add(word)
            else:
                # most_similar returns words in descending order of similarity,
                # so if we fall below the threshold we can break early.
                break
    
    TARGETS = expanded_targets
    TARGETS_ARE_EXPANDED = True
    
def set_kin_if_words(threshold=0.8, topn=1000):
    """
    Expands the list of kin_if_base_words by retrieving words from the gensim_model's vocabulary
    that have a cosine similarity >= threshold with any of the base words.
    
    Parameters:
      threshold (float): The cosine similarity threshold to consider a word similar.
      topn (int): Maximum number of similar words to retrieve for each base word.
      
    Returns:
      A set of words containing the original seed words and any candidate words with similarity >= threshold.
    """
    
    global KIN_IF_WORDS, KIN_IF_ARE_EXPANDED
    gensim_model = api.load("glove-wiki-gigaword-100")
    expanded_kin_if = set()
    expanded_kin_if = expanded_kin_if.union(KIN_IF_WORDS)
    
    for base in KIN_IF_WORDS:
        try:
            similar_words = gensim_model.most_similar(base, topn=topn)
        except KeyError:
            continue
        
        for word, sim in similar_words:
            if sim >= threshold:
                expanded_kin_if.add(word)
            else:
                # most_similar returns words in descending order of similarity,
                # so if we fall below the threshold we can break early.
                break
              
    KIN_IF_WORDS = expanded_kin_if
    KIN_IF_ARE_EXPANDED = True


def compute_identity_to_target_score(text, target_base_words, model, tokenizer, nlp, device,
                                     alpha=0.5, language="en"):
    """
    Computes the Identity → Target (I→T) score.

    Masks first-person PLURAL (collective) pronouns in the text and computes how
    likely the masked positions are filled by first-person SINGULAR (identity)
    pronouns.  Only the I/T pronoun pair is used; the *target_base_words* argument
    is accepted for API compatibility but is no longer used in this score.

    Parameters:
      text (str): The input text.
      target_base_words (set): Accepted for API compatibility (unused).
      model, tokenizer, device: The masked language model, its tokenizer, and the torch device.
      nlp: A spaCy language model used for tokenisation.
      alpha (float): Exponent applied to each word probability (default 0.5).
      language (str): BCP-47 language tag (default "en").

    Returns:
      float: The computed Identity → Target score.
    """
    identity_words, collective_pronouns = get_pronouns_for_language(language)
    # Mask the collective/plural pronouns (T) in the text.
    masked_text = mask_entities(text, base_words=collective_pronouns, nlp=nlp)
    # Compute score: how likely are singular identity pronouns (I) to fill those masks?
    return compute_score(masked_text, identity_words, model, tokenizer, device, alpha=alpha)


def compute_target_to_identity_score(text, target_base_words, model, tokenizer, nlp, device,
                                     alpha=0.5, language="en"):
    """
    Computes the Target → Identity (T→I) score.

    Masks first-person SINGULAR (identity) pronouns in the text and computes how
    likely the masked positions are filled by first-person PLURAL (collective)
    pronouns.  Only the I/T pronoun pair is used; the *target_base_words* argument
    is accepted for API compatibility but is no longer used in this score.

    Parameters:
      text (str): The input text.
      target_base_words (set): Accepted for API compatibility (unused).
      model, tokenizer, device: The masked language model, its tokenizer, and the torch device.
      nlp: A spaCy language model used for tokenisation.
      alpha (float): Exponent applied to each word probability (default 0.5).
      language (str): BCP-47 language tag (default "en").

    Returns:
      float: The computed Target → Identity score.
    """
    identity_words, collective_pronouns = get_pronouns_for_language(language)
    # Mask the singular identity pronouns (I) in the text.
    masked_text = mask_entities(text, base_words=identity_words, nlp=nlp)
    # Compute score: how likely are collective/plural pronouns (T) to fill those masks?
    return compute_score(masked_text, collective_pronouns, model, tokenizer, device, alpha=alpha)


def compute_fusion_proximity_score(identity_to_target_score, target_to_identity_score):
    """
    Computes the overall Identity Fusion Score as a harmonic mean of the two directional scores.

    Equation:
        f_{(I,T)} = (2 * S_{I→T} * S_{T→I}) / (S_{I→T} + S_{T→I})

    Parameters:
      identity_to_target_score (float): The score from identity to target.
      target_to_identity_score (float): The score from target to identity.

    Returns:
      float: The harmonic mean fusion score.
    """
    if identity_to_target_score + target_to_identity_score == 0:
        return 0.0
    return (2 * identity_to_target_score * target_to_identity_score) / (identity_to_target_score + target_to_identity_score)
  
  
def compute_kin_fusion_score(text, target_base_words, model, tokenizer, nlp, device,
                             alpha=0.5, language="en"):
    """
    Computes the Kin → Target score.
    
    This function expands target_base_words and kin vocabularies (via set_targets with gensim),
    masks target-related words in the text (using spaCy NER and the expanded word sets),
    and then computes the log-average probability that these masks are filled by kin-related
    candidate words.

    Parameters:
        text (str): The input text.
        target_base_words (set): List of base target-related words.
        model, tokenizer, device: The masked language model, its tokenizer, and the torch device.
        nlp: A spaCy language model for NER.
        alpha (float): Exponent applied to each word probability (default 0.5).
        language (str): BCP-47 language tag (default "en"); reserved for future use.

    Returns:
        float: The computed Kin → Target score.
    """
    # Expand the target words list.
    global KIN_IF_ARE_EXPANDED, KIN_IF_WORDS, TARGETS, TARGETS_ARE_EXPANDED
    if not KIN_IF_ARE_EXPANDED:
        set_kin_if_words()
    if not TARGETS_ARE_EXPANDED:
        set_targets(target_base_words)
    # Mask the target-related words.
    masked_text = mask_entities(text, base_words=TARGETS, nlp=nlp,
                                entity_labels=["ORG", "NORP", "GPE"])
    # Compute score using the kin identity words.
    return compute_score(masked_text, KIN_IF_WORDS, model, tokenizer, device, alpha=alpha)
