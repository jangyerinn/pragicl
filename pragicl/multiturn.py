"""
Multi-turn Pragmatic Clarification Module + Self-clarification.

진입 조건  margin(1위-2위) ≤ threshold  (margin > threshold 이면 단일턴 결과로 확정)

매 턴 t (최대 max_turns)
  A. Slot Detector   상위 2개 후보를 (verb, target, destination) 요소로 분해해서
                     값이 갈리는 슬롯을 찾음. 이미 다룬 슬롯은 피함.
  B. Speaker S1      그 슬롯에 대해 두 후보를 가르는 Yes/No 질문 후보를 n개 만들고,
                     현재 belief에서 기대 정보이득(구분력)이 가장 큰 질문을 고름.
                     → 장면 + 검색된 같은 환경 예시(화용 관습)를 보고 질문에 답함: P(Yes)
  C. Listener L1     각 후보를 정답으로 가정했을 때 답이 Yes일 확률 l_i = P(Yes | c_i, q)
                     likelihood_i = P(Yes)·l_i + (1-P(Yes))·(1-l_i)   (답의 확신도 반영)
                     log b'_i = log b_i + w·log likelihood_i ,  logsumexp 정규화
                     w = β + (1-β)·IG/ln2  (질문 구분력이 클수록 크게 반영, 최대 1)
  margin > threshold 이면 종료

주의 (해석): 사용자 개입이 없으므로 B의 답은 같은 모델이 같은 장면·명령에서 만든 것이다.
  외부에서 새 정보가 들어오는 것이 아니라 '슬롯 단위로 쪼갠 질문으로 다시 묻는' 분해 추론
  (question decomposition / self-consistency)에 가깝다. 단일턴 근거를 다시 세는 셈이라
  w ≤ 1 로 갱신 강도를 줄이고(tempered update), 결과를 '외부 증거로 인한 갱신'이라 해석하지 않는다.

Self-clarification (턴을 다 써도 margin ≤ threshold 일 때)
  scene_qa (기본): 두 후보를 가르는 '장면 관찰 질문'(객체 존재·위치·상태)을 만들고
      동일 장면 이미지로 직접 답한 뒤(P(Yes)), 각 후보가 맞다면 그 답이 Yes일 확률을
      likelihood로 써서 belief를 한 번 더 갱신한다. 사용자의 의도·선호를 묻는 질문은 제외.
  feasibility: 후보마다 '이 장면에서 실행 가능한가'를 이미지로 직접 확인.
      방해 후보가 다른 장면의 행동이면 과제 구성의 허점을 이용하게 되므로 보조 실험용.
  어느 경우든 사용자에게는 묻지 않고, posterior 최대 후보를 항상 출력한다.
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

from . import prompts
from .rsa import entropy, margin
from .text_utils import parse_action, phrase_same, relation_compatible

LN2 = math.log(2)
_AMB2SLOT = {"pronoun_ambiguity": "reference", "object_omission": "object",
             "destination_omission": "destination", "indirect_instruction": "task_category",
             "attribute_reference": "reference", "category_reference": "reference",
             "spatial_reference": "reference", "verb_omission": "action"}
_REFERENCE_TYPES = {"pronoun_ambiguity", "attribute_reference", "category_reference",
                    "spatial_reference"}


# 수식
def _hb(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1 - 1e-9)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def expected_info_gain(belief: np.ndarray, lik_yes: np.ndarray) -> float:
    """IG = H(answer) − Σ_i b_i H(answer | c_i)"""
    p_yes = float(np.dot(belief, lik_yes))
    return float(_hb(p_yes) - np.dot(belief, _hb(lik_yes)))


def belief_update(belief: np.ndarray, lik_yes: np.ndarray, p_answer_yes: float,
                  weight: float) -> np.ndarray:
    """log-space posterior update. 확률을 곱하지 않고 log 합 + logsumexp."""
    lik = p_answer_yes * lik_yes + (1 - p_answer_yes) * (1 - lik_yes)
    log_post = np.log(np.clip(belief, 1e-12, None)) + weight * np.log(np.clip(lik, 1e-12, None))
    log_post -= log_post.max()
    log_post -= np.log(np.exp(log_post).sum())
    return np.exp(log_post)


# 결과 구조
@dataclass
class TurnRecord:
    turn: int
    kind: str                    # "multiturn" | "self_clarification"
    slot: str
    slot_source: str
    question: str
    question_candidates: list
    info_gain: float
    weight: float
    answer_p_yes: float
    lik_yes: list
    belief_before: list
    belief_after: list
    margin_before: float
    margin_after: float
    entropy_before: float
    entropy_after: float


@dataclass
class MultiTurnResult:
    resolved_action: str
    final_belief: list
    initial_belief: list
    entered: bool
    n_turns: int
    used_self_clarification: bool
    turns: list = field(default_factory=list)
    initial_margin: float = 0.0
    final_margin: float = 0.0
    initial_entropy: float = 0.0
    final_entropy: float = 0.0

    @property
    def uncertainty_reduced(self) -> float:
        return self.initial_entropy - self.final_entropy

    def to_dict(self) -> dict:
        d = asdict(self)
        d["uncertainty_reduced"] = self.uncertainty_reduced
        return d


# Slot Detector
def _phrases_differ(a: str, b: str) -> bool:
    return not phrase_same(a, b)


def detect_slot(candidates: list[str], belief: np.ndarray, used: set[str],
                amb_types: list[str]) -> tuple[str, str]:
    idx = np.argsort(-belief)
    e1, e2 = parse_action(candidates[idx[0]]), parse_action(candidates[idx[1]])
    differing = []
    if _phrases_differ(e1.target, e2.target):
        differing.append("reference" if _REFERENCE_TYPES & set(amb_types) else "object")
    if (_phrases_differ(e1.destination, e2.destination)
            or not relation_compatible(e1.relation, e2.relation)):
        differing.append("destination")
    if e1.verb_canon != e2.verb_canon:
        differing.append("action")
    for s in differing:
        if s not in used:
            return s, "candidate_diff"
    if differing:
        return differing[0], "candidate_diff_repeat"
    for t in amb_types:
        s = _AMB2SLOT.get(t)
        if s and s not in used:
            return s, "ambiguity_type"
    return "task_category", "default"


# 모듈
class MultiTurnClarifier:
    def __init__(self, scorer, threshold: float = 0.20, max_turns: int = 2,
                 beta: float = 0.35, n_questions: int = 2,
                 use_self_clarification: bool = True, self_clar_mode: str = "scene_qa",
                 min_belief: float = 0.02, min_info_gain: float = 0.05, debug: bool = False,
                 answer_mode: str = "yesno"):
        self.scorer = scorer
        self.threshold = threshold
        self.max_turns = max_turns
        self.beta = beta
        self.n_questions = n_questions
        self.use_self_clarification = use_self_clarification
        self.self_clar_mode = self_clar_mode
        self.min_belief = min_belief
        self.min_info_gain = min_info_gain
        self.debug = debug
        self.answer_mode = answer_mode   # "yesno" (Yes/No 질문) | "evidence" (묘사 문장)

    # 질문 생성 (S1)
    _YN_START = ("is ", "are ", "does ", "do ", "did ", "should ", "can ", "could ", "will ",
                 "would ", "has ", "have ", "was ", "were ")

    @classmethod
    def _parse_questions(cls, text: str, n: int) -> list[str]:
        """Yes/No로 답할 수 있는 질문만. 'A or B?' 같은 선택형은 Yes/No 확률로 해석할 수 없어 버린다."""
        out = []
        for line in (text or "").splitlines():
            q = re.sub(r"^\s*(?:[-*•]|\d+[.)]|Q\d*[:.)])\s*", "", line).strip()
            ql = q.lower()
            if (len(q) > 8 and q.endswith("?") and ql.startswith(cls._YN_START)
                    and not re.search(r"\bor\b", ql) and q not in out):
                out.append(q)
        return out[:n]

    @staticmethod
    def _template_questions(slot: str, top1: str, top2: str) -> list[str]:
        e1, e2 = parse_action(top1), parse_action(top2)
        if slot in ("object", "reference"):
            qs = [f"Does the command refer to the {e1.target}?", f"Does the command refer to the {e2.target}?"]
        elif slot == "destination":
            qs = [f"Should the object go {e1.relation} the {e1.destination}?".replace("  ", " "),
                  f"Should the object go {e2.relation} the {e2.destination}?".replace("  ", " ")]
        else:
            qs = [f"Does the speaker want the robot to {top1[0].lower() + top1[1:]}?"]
        return [q for q in qs if q and "  " not in q]

    def _propose(self, image, context, command, top1, top2, slot):
        prompt = prompts.speaker_question_prompt(context, command, top1, top2, slot, self.n_questions)
        content = ([{"type": "image", "image": image}] if image is not None else []) + \
                  [{"type": "text", "text": prompt}]
        qs = []
        try:
            qs = self._parse_questions(self.scorer.generate(None, content, max_new_tokens=96),
                                       self.n_questions)
        except Exception as e:
            if self.debug:
                print("[MT] question generation failed:", repr(e))
        if not qs:
            qs = self._template_questions(slot, top1, top2)[: self.n_questions]
        return qs

    # L1 likelihood
    def _lik_yes(self, command, candidates, belief, question) -> np.ndarray:
        lik = np.full(len(candidates), 0.5)
        for i, c in enumerate(candidates):
            if belief[i] < self.min_belief:      # 무시해도 되는 후보는 중립값
                continue
            prompt = prompts.listener_likelihood_prompt(command, c, question)
            lik[i] = self.scorer.yes_no(None, [{"type": "text", "text": prompt}])
        return lik

    def _answer(self, image, context, command, question, top1, top2) -> float:
        text = prompts.speaker_answer_prompt(context, command, question, top1, top2)
        content = ([{"type": "image", "image": image}] if image is not None else []) + \
                  [{"type": "text", "text": text}]
        return float(self.scorer.yes_no(None, content))

    def _weight(self, ig: float) -> float:
        """질문 구분력(IG)이 min_info_gain보다 작으면 갱신하지 않는다 (0). 그 이상이면 β~1."""
        if ig < self.min_info_gain:
            return 0.0
        return self.beta + (1 - self.beta) * min(1.0, max(0.0, ig) / LN2)

    def _record(self, turn_no, kind, slot, slot_src, question, questions, ig, w, p_yes,
                lik, belief, new) -> TurnRecord:
        return TurnRecord(
            turn=turn_no, kind=kind, slot=slot, slot_source=slot_src, question=question,
            question_candidates=questions, info_gain=ig, weight=w, answer_p_yes=p_yes,
            lik_yes=lik.round(4).tolist(), belief_before=belief.round(4).tolist(),
            belief_after=new.round(4).tolist(), margin_before=margin(belief),
            margin_after=margin(new), entropy_before=entropy(belief),
            entropy_after=entropy(new))

    def _one_step(self, turn_no, image, context, command, candidates, belief,
                  slot, slot_src, asked: set) -> tuple[np.ndarray, TurnRecord]:
        """멀티턴 한 턴: S1 질문 선택 → 화자 관점 응답 → L1 갱신."""
        idx = np.argsort(-belief)
        top1, top2 = candidates[idx[0]], candidates[idx[1]]
        questions = [q for q in self._propose(image, context, command, top1, top2, slot)
                     if q.lower() not in asked]
        if not questions:  # 이미 물어본 질문만 나오면 템플릿으로 대체
            questions = [q for q in self._template_questions(slot, top1, top2)
                         if q.lower() not in asked] or [f"Is the intended action: {top1}?"]

        best = None
        for q in questions:
            lik = self._lik_yes(command, candidates, belief, q)
            ig = expected_info_gain(belief, lik)
            if best is None or ig > best[2]:
                best = (q, lik, ig)
        q, lik, ig = best
        asked.add(q.lower())
        p_yes = self._answer(image, context, command, q, top1, top2)
        w = self._weight(ig)
        new = belief_update(belief, lik, p_yes, w) if w > 0 else belief.copy()
        rec = self._record(turn_no, "multiturn", slot, slot_src, q, questions, ig, w,
                           p_yes, lik, belief, new)
        if self.debug:
            print(f"[MT] t{turn_no} slot={slot} q='{q}' IG={ig:.3f} "
                  f"P(Yes)={p_yes:.2f} margin {rec.margin_before:.3f}→{rec.margin_after:.3f}")
        return new, rec

    def _evidence_step(self, turn_no, image, context, command, candidates, belief,
                       slot, slot_src) -> tuple[np.ndarray, TurnRecord]:
        """
        answer_mode="evidence": Yes/No 대신 묘사 문장을 근거로 쓴다
          S1 : 후보 목록 없이 장면만 보고 '화자가 가리킨 것'을 한 문장으로 묘사 (자기 선택을 포장하지 않도록)
          L1 : l_i = P(Yes | 후보 c_i가 그 묘사와 맞는가)   (텍스트만)
          log b'_i = log b_i + w·log l_i ,  w = β + (1-β)·|l_top1 − l_top2|  (상위 두 후보를 가르는 만큼 반영)
        """
        text = prompts.evidence_prompt(context, command, slot)
        content = ([{"type": "image", "image": image}] if image is not None else []) + \
                  [{"type": "text", "text": text}]
        try:
            ev = (self.scorer.generate(None, content, max_new_tokens=48) or "").strip().split("\n")[0]
        except Exception as e:
            if self.debug:
                print("[MT] evidence generation failed:", repr(e))
            ev = ""
        lik = np.full(len(candidates), 0.5)
        if ev:
            scored = []
            for i, c in enumerate(candidates):
                if belief[i] >= self.min_belief:
                    lik[i] = self.scorer.yes_no(
                        None, [{"type": "text", "text": prompts.evidence_likelihood_prompt(command, c, ev)}])
                    scored.append(i)
            # 건너뛴 후보는 중립(0.5)이 아니라 계산된 값의 최솟값 → 묘사와 안 맞는 후보들 사이에서 어부지리 방지
            if scored:
                lo = float(min(lik[i] for i in scored))
                for i in range(len(candidates)):
                    if i not in scored:
                        lik[i] = lo
            # 0에 가까운 값끼리의 비율(0.0015 vs 0.0001)이 갱신을 좌우하지 않도록 자른다
            lik = np.clip(lik, 0.05, 0.95)
        idx = np.argsort(-belief)
        gap = float(abs(lik[idx[0]] - lik[idx[1]]))
        w = self.beta + (1 - self.beta) * gap if ev else 0.0
        new = belief_update(belief, lik, 1.0, w) if w > 0 else belief.copy()
        rec = self._record(turn_no, "multiturn", slot, slot_src, ev, [], gap, w, float("nan"),
                           lik, belief, new)
        if self.debug:
            print(f"[MT] t{turn_no} evidence='{ev}' gap={gap:.2f} margin {rec.margin_before:.3f}->{rec.margin_after:.3f}")
        return new, rec

    def _scene_questions(self, image, command, top1, top2) -> list[str]:
        content = [{"type": "image", "image": image},
                   {"type": "text", "text": prompts.scene_question_prompt(
                       command, top1, top2, self.n_questions)}]
        qs = []
        try:
            qs = self._parse_questions(self.scorer.generate(None, content, max_new_tokens=96),
                                       self.n_questions)
        except Exception as e:
            if self.debug:
                print("[MT] scene question generation failed:", repr(e))
        if not qs:   # 템플릿: 두 후보에서 갈리는 요소가 장면에 있는지
            e1, e2 = parse_action(top1), parse_action(top2)
            if _phrases_differ(e1.target, e2.target):
                names = [e1.target, e2.target]
            else:
                names = [e1.destination, e2.destination]
            qs = [f"Is there a {n} in the scene?" for n in names if n.strip()][: self.n_questions]
        return qs

    def _self_clarify_scene_qa(self, turn_no, image, command, candidates,
                               belief) -> tuple[np.ndarray, TurnRecord]:
        """
        장면 관찰 질문 생성 → 동일 장면 이미지로 자답 → belief 재갱신.
          l_i = P(Yes | 후보 c_i가 이 장면에서 맞는 행동, q)   (텍스트만, 장면 비의존)
          a   = P(Yes | image, q)                               (이미지만, 의도 비의존)
          likelihood_i = a·l_i + (1-a)·(1-l_i),  w = β + (1-β)·IG/ln2
        """
        idx = np.argsort(-belief)
        top1, top2 = candidates[idx[0]], candidates[idx[1]]
        questions = self._scene_questions(image, command, top1, top2)
        if not questions:
            questions = [f"Can the action '{top1}' be carried out in this scene?"]
        best = None
        for q in questions:
            lik = np.full(len(candidates), 0.5)
            for i, c in enumerate(candidates):
                if belief[i] >= self.min_belief:
                    lik[i] = self.scorer.yes_no(
                        None, [{"type": "text", "text": prompts.scene_likelihood_prompt(c, q)}])
            ig = expected_info_gain(belief, lik)
            if best is None or ig > best[2]:
                best = (q, lik, ig)
        q, lik, ig = best
        a = float(self.scorer.yes_no(None, [{"type": "image", "image": image},
                                            {"type": "text", "text": prompts.scene_answer_prompt(q)}]))
        w = self._weight(ig)
        new = belief_update(belief, lik, a, w) if w > 0 else belief.copy()
        rec = self._record(turn_no, "self_clarification", "scene", "scene_qa", q, questions,
                           ig, w, a, lik, belief, new)
        if self.debug:
            print(f"[MT] self-clar q='{q}' IG={ig:.3f} P(Yes|img)={a:.2f} "
                  f"margin {rec.margin_before:.3f}->{rec.margin_after:.3f}")
        return new, rec

    def _self_clarify(self, turn_no, image, command, candidates, belief):
        if self.self_clar_mode == "feasibility":
            return self._self_clarify_feasibility(turn_no, image, command, candidates, belief)
        return self._self_clarify_scene_qa(turn_no, image, command, candidates, belief)

    def _self_clarify_feasibility(self, turn_no, image, command, candidates,
                                  belief) -> tuple[np.ndarray, TurnRecord]:
        """
        Self-clarification: 각 후보가 이 장면에서 실행 가능한지 이미지로 직접 확인.
          f_i = P(Yes | image, "후보 c_i가 실행 가능한가")
          log b'_i = log b_i + w·log f_i ,  w = β + (1-β)·|f_top1 − f_top2|
        상위 두 후보의 실행 가능성이 비슷하면 거의 반영하지 않고, 크게 갈릴수록 강하게 반영한다.
        """
        feas = np.full(len(candidates), 0.5)
        for i, c in enumerate(candidates):
            if belief[i] < self.min_belief:
                continue
            content = [{"type": "image", "image": image},
                       {"type": "text", "text": prompts.feasibility_prompt(command, c)}]
            feas[i] = float(self.scorer.yes_no(None, content))
        idx = np.argsort(-belief)
        gap = abs(feas[idx[0]] - feas[idx[1]])
        w = self.beta + (1 - self.beta) * gap
        new = belief_update(belief, feas, 1.0, w)   # p_answer_yes=1 → likelihood = f_i
        rec = self._record(turn_no, "self_clarification", "feasibility", "scene_check",
                           "[per-candidate feasibility check]", [], gap, w, float("nan"),
                           feas, belief, new)
        if self.debug:
            print(f"[MT] self-clar feas(top2)=({feas[idx[0]]:.2f},{feas[idx[1]]:.2f}) w={w:.2f} "
                  f"margin {rec.margin_before:.3f}→{rec.margin_after:.3f}")
        return new, rec

    # 메인
    def run(self, image, command: str, candidates: list[str], initial_belief,
            context: Optional[list[tuple[str, str]]] = None,
            amb_types: Optional[list[str]] = None) -> MultiTurnResult:
        """context: 검색된 예시 [(command, action)] — 화용 관습 근거 (target 환경 이름 대신)."""
        if len(candidates) < 2:
            raise ValueError("후보가 2개 이상 필요합니다.")
        b0 = np.asarray(initial_belief, dtype=float)
        b0 = b0 / b0.sum()
        belief = b0.copy()
        amb_types = amb_types or []
        res = MultiTurnResult(resolved_action="", final_belief=[], initial_belief=b0.round(4).tolist(),
                              entered=False, n_turns=0, used_self_clarification=False,
                              initial_margin=margin(b0), initial_entropy=entropy(b0))

        if margin(belief) > self.threshold:
            res.resolved_action = candidates[int(np.argmax(belief))]
            res.final_belief, res.final_margin, res.final_entropy = res.initial_belief, res.initial_margin, res.initial_entropy
            return res

        res.entered = True
        used: set[str] = set()
        asked: set[str] = set()
        for t in range(1, self.max_turns + 1):
            slot, src = detect_slot(candidates, belief, used, amb_types)
            used.add(slot)
            if self.answer_mode == "evidence":
                belief, rec = self._evidence_step(t, image, context, command,
                                                  candidates, belief, slot, src)
            else:
                belief, rec = self._one_step(t, image, context, command,
                                             candidates, belief, slot, src, asked)
            res.turns.append(asdict(rec))
            res.n_turns = t
            if margin(belief) > self.threshold:
                break

        if (margin(belief) <= self.threshold and self.use_self_clarification
                and image is not None):
            belief, rec = self._self_clarify(len(res.turns) + 1, image, command,
                                             candidates, belief)
            res.turns.append(asdict(rec))
            res.used_self_clarification = True

        res.resolved_action = candidates[int(np.argmax(belief))]
        res.final_belief = belief.round(4).tolist()
        res.final_margin, res.final_entropy = margin(belief), entropy(belief)
        return res
