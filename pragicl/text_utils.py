"""
텍스트 유틸 + action 요소 분해 (verb / target / relation / destination).

요소 분해는 세 곳에서 공통으로 쓴다.
  - Slot Detector: 상위 후보들을 요소 단위로 비교해 어느 슬롯이 갈리는지 찾음
  - 화용적 사전의 조작 태스크 분포 p_task
  - Element Score = Target 0.5 + Destination 0.5 (평가 지표)
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

ARTICLES = {"the", "a", "an"}
STOPWORDS = ARTICLES | {
    "and", "then", "please", "it", "them", "its", "of", "with", "from", "up",
    "down", "is", "are", "be", "that", "which", "this", "these", "those",
    "so", "you", "your", "for", "will", "can", "could", "would", "just",
}

# 길이가 긴 전치사구가 먼저 매칭되도록 정렬해 둔다.
PREPOSITIONS = sorted([
    "on top of", "in front of", "next to", "to the left of", "to the right of",
    "on the left side of", "on the right side of", "in the middle of",
    "inside of", "in between", "onto", "into", "toward", "towards", "beside",
    "behind", "under", "underneath", "above", "below", "near", "between",
    "inside", "on", "in", "to", "at", "by", "over",
], key=len, reverse=True)

VERB_PHRASES = sorted([
    "pick up", "throw away", "turn on", "turn off", "put away", "take out",
    "put", "place", "move", "bring", "take", "carry", "hang", "throw",
    "discard", "open", "close", "clean", "wipe", "organize", "arrange",
    "stack", "insert", "pour", "push", "pull", "turn", "press", "give",
    "hand", "fold", "get", "grab", "set", "drop", "return", "store",
    "transfer", "slide", "lift", "pick", "fetch", "tidy", "remove",
], key=len, reverse=True)

VERB_CANON = {
    "pick up": "pick_place", "pick": "pick_place", "put": "pick_place",
    "place": "pick_place", "move": "pick_place", "take": "pick_place",
    "carry": "pick_place", "insert": "pick_place", "set": "pick_place",
    "drop": "pick_place", "transfer": "pick_place", "slide": "pick_place",
    "lift": "pick_place", "store": "pick_place", "put away": "pick_place",
    "return": "pick_place", "grab": "pick_place", "get": "bring",
    "bring": "bring", "fetch": "bring", "give": "bring", "hand": "bring",
    "hang": "hang", "throw": "discard", "throw away": "discard",
    "discard": "discard", "remove": "discard", "take out": "discard",
    "open": "open", "close": "close", "clean": "clean", "wipe": "clean",
    "tidy": "organize", "organize": "organize", "arrange": "organize",
    "stack": "organize", "pour": "pour", "push": "push", "pull": "pull",
    "turn": "toggle", "turn on": "toggle", "turn off": "toggle",
    "press": "toggle", "fold": "fold",
}
TASK_CATEGORIES = [
    "pick_place", "bring", "hang", "discard", "open", "close", "clean",
    "organize", "pour", "push", "pull", "toggle", "fold", "other",
]

# "~ lying on the desk on the hook" 처럼 대상 수식어 안의 전치사를 건너뛰기 위한 단서
_MODIFIER_CUES = {"lying", "sitting", "located", "placed", "standing",
                  "hanging", "that", "which", "is", "are", "left", "kept"}


def normalize_text(s: str) -> str:
    s = (s or "").lower().strip()
    s = re.sub(r"[“”\"'`]", "", s)
    s = re.sub(r"[^\w\s가-힣-]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+|[가-힣]+", (s or "").lower())


def content_words(s: str) -> set[str]:
    return {t for t in tokens(s) if t not in STOPWORDS and len(t) > 1}


def strip_articles(s: str) -> str:
    return " ".join(w for w in s.split() if w not in ARTICLES).strip()


@dataclass
class ActionElements:
    verb: str = ""
    verb_canon: str = "other"
    target: str = ""
    relation: str = ""
    destination: str = ""

    def as_dict(self) -> dict:
        return {"verb": self.verb, "verb_canon": self.verb_canon,
                "target": self.target, "relation": self.relation,
                "destination": self.destination}


def _split_at_preposition(rest: str) -> tuple[str, str, str]:
    """rest = '<target> <prep> <destination>' → (target, prep, destination)."""
    words = rest.split()
    i = 0
    while i < len(words):
        for prep in PREPOSITIONS:
            pw = prep.split()
            if words[i:i + len(pw)] == pw and i > 0:
                before = words[max(0, i - 2):i]
                if any(w in _MODIFIER_CUES for w in before):
                    break  # 대상 수식어 안의 전치사 → 건너뜀
                return (" ".join(words[:i]), prep, " ".join(words[i + len(pw):]))
        i += 1
    return rest, "", ""


@lru_cache(maxsize=65536)
def parse_action(text: str) -> ActionElements:
    """결과는 캐시되므로 반환값을 수정하지 말 것."""
    s = normalize_text(text)
    s = re.sub(r"^please\s+", "", s)
    el = ActionElements()
    if not s:
        return el

    rest = s
    for vp in VERB_PHRASES:
        if s == vp or s.startswith(vp + " "):
            el.verb = vp
            rest = s[len(vp):].strip()
            break
    if not el.verb:
        el.verb = s.split()[0]
        rest = " ".join(s.split()[1:])
    el.verb_canon = VERB_CANON.get(el.verb, "other")

    # "X and move it onto Y" 형태
    m = re.match(
        r"^(.*?)\s+and\s+(?:then\s+)?(?:move|put|place|set|drop|bring|carry|hang|"
        r"insert|store|transfer|take|slide|throw|return)\s+(?:it|them)\b\s*(.*)$",
        rest,
    )
    if m:
        target_part, dest_part = m.group(1), m.group(2)
        rel, dest = "", dest_part
        for prep in PREPOSITIONS:
            if dest_part == prep or dest_part.startswith(prep + " "):
                rel, dest = prep, dest_part[len(prep):].strip()
                break
    else:
        target_part, rel, dest = _split_at_preposition(rest)

    el.target = strip_articles(target_part)
    el.relation = rel
    el.destination = strip_articles(dest)
    return el


def _head(s: str) -> str:
    ws = [t for t in tokens(s) if t not in STOPWORDS]
    return ws[-1] if ws else ""


def phrase_same(a: str, b: str) -> bool:
    """
    두 명사구가 같은 대상을 가리키는지 (엄격한 기준).
    중심어(마지막 내용어)가 같고, 한쪽 내용어 집합이 다른 쪽에 포함되어야 한다.
      'black tray' ~ 'tray'               → 같음 (수식어 생략)
      'chocolate chips' ~ 'potato chips'  → 다름
    """
    A, B = content_words(a), content_words(b)
    if not A and not B:
        return True
    if not A or not B:
        return False
    return _head(a) == _head(b) and (A <= B or B <= A)


_REL_CANON = {"onto": "on", "on": "on", "on top of": "on", "over": "on", "above": "on",
              "into": "in", "in": "in", "inside": "in", "inside of": "in"}
_REL_WILDCARD = {"", "to", "at", "toward", "towards"}


def relation_compatible(r1: str, r2: str) -> bool:
    """'to'처럼 의미가 약한 전치사는 아무 관계와도 호환으로 본다."""
    if r1 in _REL_WILDCARD or r2 in _REL_WILDCARD:
        return True
    return _REL_CANON.get(r1, r1) == _REL_CANON.get(r2, r2)


def same_elements(a: str, b: str) -> bool:
    """두 action이 (동사 범주, 대상, 관계, 목적지) 수준에서 사실상 같은 행동인가."""
    if normalize_text(a) == normalize_text(b):
        return True
    ea, eb = parse_action(a), parse_action(b)
    return (ea.verb_canon == eb.verb_canon and phrase_same(ea.target, eb.target)
            and phrase_same(ea.destination, eb.destination)
            and relation_compatible(ea.relation, eb.relation))


def phrase_match(gold: str, pred: str, min_overlap: float = 0.5) -> bool:
    """gold 구의 핵심 단어 중 min_overlap 이상이 pred 구에 들어 있으면 일치."""
    g = content_words(gold)
    if not g:
        return not content_words(pred)
    p = content_words(pred)
    return len(g & p) / len(g) >= min_overlap


def same_action(a: str, b: str) -> bool:
    return normalize_text(a) == normalize_text(b)
