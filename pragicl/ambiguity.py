"""
Query Ambiguity Estimation — 규칙 기반 1차 필터 + LLM 자기추정 2차.

  - 규칙이 하나라도 유형을 잡으면 LLM을 부르지 않는다 (연산 절약).
  - 규칙이 아무것도 못 잡으면 LLM이 유형 정의를 보고 직접 추정한다.
  - 한 명령이 여러 유형을 동시에 가질 수 있어 다중 레이블(set)로 반환한다.
  - 한국어는 어절에 조사·어미가 붙으므로 토큰 일치가 아니라 부분 문자열로 검사한다.

유형 (기본 4종 + 데이터에서 자주 나오는 4종)
  object_omission       대상 생략              "Clean up", "치워줘"
  destination_omission  목적지 생략/지시어      "Move the salt up there", "Move the milk"
  pronoun_ambiguity     대명사                 "Put it there", "the red one", "그거"
  indirect_instruction  간접 지시              "The table is messy", "salt should be on the tray"
  attribute_reference   속성으로만 지칭         "the white seasoning", "the red object"
  category_reference    상위 범주로 지칭        "the drink", "the snack", "the seasoning"
  spatial_reference     상대 위치로 지칭        "the left one", "the drink to the right of ..."
  verb_omission         동사 없는 조각 명령     "ketchup on top of the black tray"
4종만으로는 이 데이터 명령의 절반 이상이 규칙에 걸리지 않아 LLM으로 넘어갔다.
"""
from __future__ import annotations

import json
import os
import re
from typing import Optional

from .text_utils import PREPOSITIONS, VERB_PHRASES, tokens

RULE_VERSION = "v2"   # 규칙이 바뀌면 올려서 캐시를 무효화한다

BASE_TYPES = ["object_omission", "destination_omission",
              "pronoun_ambiguity", "indirect_instruction"]
EXTRA_TYPES = ["attribute_reference", "category_reference", "spatial_reference", "verb_omission"]
AMBIGUITY_TYPES = BASE_TYPES + EXTRA_TYPES
CLEAR = "clear"

TYPE_DEFINITIONS = {
    "object_omission": "the object to manipulate is not stated (e.g. 'clean up', '치워줘')",
    "destination_omission": "where to put the object is missing or only given as a deictic "
                            "word like 'there/over there' (e.g. 'move the cup there', '저기 놔줘')",
    "pronoun_ambiguity": "the object is referred to by a pronoun such as 'it', 'that', "
                         "'the red one' (e.g. '그거 줘')",
    "indirect_instruction": "the request is implied rather than stated as an imperative "
                            "(e.g. 'the table is messy', 'the salt should be on the tray')",
    "attribute_reference": "the object is named only by a color/shape attribute "
                           "(e.g. 'the white seasoning', 'the red object')",
    "category_reference": "the object is named only by a general category "
                          "(e.g. 'the drink', 'the snack', 'the tool')",
    "spatial_reference": "the object is identified by its relative position "
                         "(e.g. 'the left one', 'the drink to the right of the chips')",
    "verb_omission": "the command has no verb (e.g. 'ketchup on top of the tray')",
}

EN_DEMONSTRATIVES = {"this", "that", "these", "those"}
KO_PRONOUNS = ["이거", "그거", "저거", "이것", "그것", "저것", "이걸", "그걸", "저걸"]
EN_DEICTIC = {"there", "here"}
KO_DEICTIC = ["여기", "저기", "거기", "이쪽", "저쪽", "그쪽", "이리", "저리"]
EN_MOVE_VERBS = {"move", "put", "place", "bring", "take", "carry", "set", "drop",
                 "transfer", "insert", "hang", "store", "slide", "return", "pick"}
KO_VERBS = ["옮겨", "넣어", "놓아", "놔", "둬", "올려", "갖다", "가져", "치워", "정리",
            "집어", "버려", "열어", "닫아", "꺼내", "걸어", "닦아"]
KO_MOVE_VERBS = ["옮겨", "넣어", "놓아", "놔", "둬", "올려", "갖다", "가져", "걸어"]
EN_LOC_NOUNS = {"table", "shelf", "bin", "counter", "sink", "fridge", "basket",
                "drawer", "rack", "floor", "cabinet", "box", "container", "desk",
                "cart", "tray", "refrigerator", "storage", "holder", "board",
                "hook", "pan", "plate", "bowl", "stand", "cup", "case"}
KO_LOC_NOUNS = ["책상", "선반", "쓰레기통", "싱크대", "냉장고", "바구니", "서랍", "바닥",
                "테이블", "조리대", "상자", "통", "카트", "쟁반", "위에", "옆에", "안에", "앞에"]
ATTRIBUTES = {"red", "blue", "white", "black", "yellow", "green", "pink", "purple", "orange",
              "brown", "gray", "grey", "silver", "gold", "golden", "transparent", "beige",
              "navy", "big", "small", "large", "little", "tall", "short", "round", "square",
              "long", "striped", "dark", "light", "colored", "colorful"}
CATEGORIES = {"object", "objects", "thing", "things", "item", "items", "stuff", "drink",
              "drinks", "beverage", "snack", "snacks", "seasoning", "sauce", "condiment",
              "container", "tool", "tools", "toy", "toys", "product", "products", "food",
              "fruit", "vegetable", "utensil", "stationery", "accessory", "cosmetic",
              "cosmetics", "clothes", "clothing", "shoe", "shoes", "doll", "spice"}
SPATIAL = {"left", "right", "front", "back", "behind", "middle", "upper", "lower", "top",
           "bottom", "leftmost", "rightmost", "nearest", "closest", "farthest", "first",
           "second", "third", "last", "rear", "center"}
INDIRECT_EN = [
    r"^(can|could|would|will) you\b", r"\bi (need|want|would like|'d like)\b",
    r"\b(is|are|looks?|seems?) (dirty|messy|empty|full|cluttered|in the way)\b",
    r"\b(too|so|very) (messy|dirty|cluttered|crowded|hot|cold)\b",
    r"\?\s*$", r"\bit would be (nice|good|great)\b", r"\bi'?m (hungry|thirsty)\b",
    r"\b(should|needs? to|has to|must) (be|go)\b", r"^let'?s\b", r"\bi hope\b",
    r"\b(is|are) (moved|placed|put|displayed|located|organized|stored|kept)\b",
    r"^[\w\s'-]+? (is|are) (on|in|at|placed|put|located)\b",
]
INDIRECT_KO = [r"더러워", r"지저분", r"배고파", r"목말라", r"필요해", r"있어\?",
               r"네요?$", r"는데$", r"했으면", r"좋겠"]

_EN_VERB_WORDS = {v.split()[0] for v in VERB_PHRASES}
_PREP_FIRST = {p.split()[0] for p in PREPOSITIONS}
_OBJ_FILLER = {"the", "a", "an", "up", "away", "please", "everything", "all", "stuff",
               "things", "out", "down", "let", "s"} | EN_DEICTIC


def _has_ko(text: str, words: list[str]) -> bool:
    return any(w in text for w in words)


def _object_region(c: str, starts_imperative: bool) -> list[str]:
    """동사 뒤 ~ 첫 전치사 앞 (명령형이 아니면 문장 처음 ~ 첫 전치사 앞)."""
    rest = c
    if starts_imperative:
        for vp in VERB_PHRASES:
            if rest.startswith(vp + " ") or rest == vp:
                rest = rest[len(vp):]
                break
    else:
        rest = re.sub(r"^let'?s\s+\w+", "", rest)
    for p in PREPOSITIONS:
        m = re.search(rf"\b{re.escape(p)}\b", rest)
        if m:
            rest = rest[:m.start()]
            break
    return tokens(rest)


def _english_pronoun(toks: list[str]) -> bool:
    for i, t in enumerate(toks):
        nxt = toks[i + 1] if i + 1 < len(toks) else None
        prv = toks[i - 1] if i > 0 else None
        if t in ("it", "them"):
            return True
        if t in ("one", "ones") and prv in ({"the", "that", "this", "which"} | ATTRIBUTES | SPATIAL):
            return True
        # this/that 뒤에 명사가 오면 한정사 ("that white seasoning") → 대명사 아님
        if t in EN_DEMONSTRATIVES and (nxt is None or nxt in _PREP_FIRST
                                       or nxt in {"and", "there", "here", "over", "up", "one"}):
            return True
    return False


def rule_tags(command: str) -> set[str]:
    raw = (command or "").strip()
    c = raw.lower()
    toks = tokens(c)
    tags: set[str] = set()
    is_ko = bool(re.search(r"[가-힣]", c))
    starts_imperative = bool(toks and toks[0] in _EN_VERB_WORDS)
    any_verb = bool(set(toks) & _EN_VERB_WORDS) or _has_ko(c, KO_VERBS)

    # 같은 문장 안에서 해소되는 대명사("pick up X and move it ...", "pull X to open it")는 제외
    c_wo_anaphora = re.sub(r"\b(?:and|to)\s+(?:then\s+)?\w+\s+(it|them)\b", " ", c)
    has_pron = _english_pronoun(tokens(c_wo_anaphora)) or _has_ko(c, KO_PRONOUNS)
    if has_pron:
        tags.add("pronoun_ambiguity")

    has_deictic = bool(set(toks) & EN_DEICTIC) or _has_ko(c, KO_DEICTIC)
    has_move = bool(set(toks) & EN_MOVE_VERBS) or _has_ko(c, KO_MOVE_VERBS)
    has_prep_phrase = any(re.search(rf"\b{re.escape(p)}\s+\w+", c) for p in PREPOSITIONS)
    has_loc = bool(set(toks) & EN_LOC_NOUNS) or _has_ko(c, KO_LOC_NOUNS)
    if has_deictic or (has_move and not (has_prep_phrase or has_loc)):
        tags.add("destination_omission")

    if is_ko:
        if any_verb and not has_pron:
            body = c
            for v in KO_VERBS:
                body = body.replace(v, " ")
            for w in KO_DEICTIC + KO_LOC_NOUNS:
                body = body.replace(w, " ")
            leftover = [t for t in tokens(body) if len(t) > 1 and t not in ("줘", "주세요", "해줘")]
            if not leftover:
                tags.add("object_omission")
        if any(re.search(p, c) for p in INDIRECT_KO) and not re.search(r"(줘|주세요|해라|하자)\s*$", c):
            tags.add("indirect_instruction")
        return tags

    obj = _object_region(c, starts_imperative)
    obj_words = [t for t in obj if t not in _OBJ_FILLER]

    # 목적어 생략: 명령형인데 동사 뒤~첫 전치사 앞에 내용어가 없음
    if starts_imperative and not has_pron and not obj_words:
        tags.add("object_omission")

    # 속성 / 범주 / 상대 위치 지칭 (대상 구간 안에서만 본다 → 'black tray' 같은 목적지는 제외)
    has_cat = bool(set(obj_words) & CATEGORIES)
    has_one = bool({"one", "ones"} & set(obj_words))
    if set(obj_words) & ATTRIBUTES and (has_cat or has_one):
        tags.add("attribute_reference")
    if has_cat:
        tags.add("category_reference")
    spatial_after_one = has_one and bool(
        re.search(r"\bones?\b(?:\s+\w+){0,4}?\s+(" + "|".join(SPATIAL) + r")\b", c))
    spatial_relative = bool(re.search(
        r"^(?:\w+\s+){0,1}(?:the\s+)?[\w\s]{1,30}?\s+(?:to the (?:left|right)(?: of)?|in front of|"
        r"behind|next to)\b", c)) and bool(re.match(r"^(remove|take out|throw|discard|pick)\b", c))
    if set(obj_words) & SPATIAL or spatial_after_one or spatial_relative:
        tags.add("spatial_reference")

    # 간접 지시 / 동사 생략
    indirect = any(re.search(p, c) for p in INDIRECT_EN)
    if not starts_imperative and indirect:
        tags.add("indirect_instruction")
    elif not any_verb:
        tags.add("verb_omission")

    return tags


class AmbiguityEstimator:
    """규칙 → (필요 시) LLM. 결과는 명령 문자열 단위로 캐시한다."""

    def __init__(self, scorer=None, use_llm: bool = True, cache_path: Optional[str] = None):
        self.scorer = scorer
        self.use_llm = use_llm and scorer is not None
        self.cache_path = cache_path
        self.cache: dict[str, dict] = {}
        if cache_path and os.path.exists(cache_path):
            try:
                self.cache = json.load(open(cache_path, encoding="utf-8"))
            except Exception:
                self.cache = {}
        self.stats = {"rule": 0, "llm": 0, "clear": 0, "cached": 0}

    def estimate(self, command: str) -> dict:
        """returns {"types": [...], "source": "rule"|"llm"|"none"}"""
        hit = self.cache.get(command)
        # LLM 없이 저장된 'clear'는 LLM을 켠 실행에서는 다시 추정한다
        if hit is not None and not (self.use_llm and hit.get("source") == "none"):
            self.stats["cached"] += 1
            return hit
        tags = rule_tags(command)
        if tags:
            out = {"types": sorted(tags), "source": "rule"}
            self.stats["rule"] += 1
        elif self.use_llm:
            out = {"types": sorted(self._llm_tags(command)), "source": "llm"}
            self.stats["llm"] += 1
        else:
            out = {"types": [CLEAR], "source": "none"}
            self.stats["clear"] += 1
        self.cache[command] = out
        return out

    def _llm_tags(self, command: str) -> set[str]:
        defs = "\n".join(f"- {k}: {v}" for k, v in TYPE_DEFINITIONS.items())
        prompt = (
            "Classify the ambiguity of a command given to a service robot.\n"
            f"Ambiguity types:\n{defs}\n- {CLEAR}: none of the above\n\n"
            f'Command: "{command}"\n'
            "A command can have several types. Answer ONLY with a comma-separated list of "
            f"type names from: {', '.join(AMBIGUITY_TYPES + [CLEAR])}"
        )
        try:
            ans = self.scorer.generate(None, [{"type": "text", "text": prompt}],
                                       max_new_tokens=32).lower()
        except Exception:
            return {CLEAR}
        found = {t for t in AMBIGUITY_TYPES if t in ans or t.replace("_", " ") in ans}
        return found or {CLEAR}

    def save(self) -> None:
        if self.cache_path:
            os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
            tmp = self.cache_path + ".tmp"
            json.dump(self.cache, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            os.replace(tmp, self.cache_path)


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)
