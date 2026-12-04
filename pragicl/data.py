"""
데이터 로더 + 장면 단위 분할 + 후보 action 생성.

읽는 경로
  0) label_filtered.json 형식 (question / answer / image_name / mode / target_object / destination)
     → 전용 파서. 환경은 image_name 'E-<n>-...' 의 <n>을 Image/0n.<이름> 폴더에 매핑한다.
       DIRECT/REASONING은 출력 형식만 다른 같은 데이터이므로 (image, question) 기준으로
       중복을 제거해 모두 쓴다 (mode_filter="all"). "Exclude from generation." 같은 쓰레기 명령은 제외.
  1) 그 밖의 형식은 흔히 쓰는 키(command/instruction, resolved_action/answer, image, env/scene,
     messages 형식 등)를 자동 탐지하는 범용 파서로 읽는다.
스키마가 다르면 scripts/inspect_data.py 로 구조를 먼저 확인하면 된다.

exemplar_id는 파일 안 순번이 아니라 (환경, 이미지 파일명, 명령) 내용으로 만든다.
→ 데이터셋을 바꿔도 임베딩 캐시가 다른 샘플의 것과 섞이지 않는다.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .text_utils import normalize_text, parse_action, phrase_same, same_elements


@dataclass
class Exemplar:
    exemplar_id: str
    env_id: str
    command: str
    resolved_action: str
    image_path: Optional[str] = None
    meta: dict = field(default_factory=dict)


@dataclass
class Environment:
    env_id: str
    exemplars: list[Exemplar] = field(default_factory=list)

    # 기존 코드 호환 (exemplar_pool 이름)
    @property
    def exemplar_pool(self) -> list[Exemplar]:
        return self.exemplars


# 공통
_CMD_KEYS = ["command", "ambiguous_command", "instruction", "query", "question", "input",
             "utterance"]
_ACT_KEYS = ["resolved_action", "resolved_command", "target_action", "gt_action",
             "answer", "output", "label", "gt"]
_ENV_KEYS = ["env_id", "env", "environment", "scene", "scene_type", "domain", "place"]
_IMG_KEYS = ["image_path", "image", "image_name", "img", "image_file", "scene_image"]
_MODE_KEYS = ["mode", "type", "split_mode", "category"]

_GARBAGE = re.compile(r"exclude from generation", re.IGNORECASE)


def _first(rec: dict, keys: list[str]):
    for k in keys:
        if k in rec and rec[k] not in (None, ""):
            return rec[k]
    return None


def _clean_env(name: str) -> str:
    name = str(name).strip()
    return re.sub(r"^\d+[._-]?", "", name) or name


def _content_id(env: str, image, command: str) -> str:
    key = f"{env}|{Path(str(image)).name if image else ''}|{normalize_text(command)}"
    return f"{env}_{hashlib.md5(key.encode('utf-8')).hexdigest()[:12]}"


def _no_mode_filter(mode_filter: Optional[str]) -> bool:
    return not mode_filter or str(mode_filter).lower() in ("all", "any", "none")


def _resolve_image(path_like, image_root: Optional[str], env_id: str) -> Optional[str]:
    if not path_like:
        return None
    p = Path(str(path_like))
    if p.is_absolute() and p.exists():
        return str(p)
    if image_root:
        root = Path(image_root)
        for cand in (root / p, root / env_id / p.name, root / p.name):
            if cand.exists():
                return str(cand)
        hits = list(root.rglob(p.name))
        if hits:
            return str(hits[0])
        return str(root / p)
    return str(p)


# 0) label_filtered.json
def _is_label_filtered(raw) -> bool:
    return (isinstance(raw, list) and bool(raw) and isinstance(raw[0], dict)
            and {"question", "answer", "image_name"} <= set(raw[0]))


def _env_folder_map(image_root: Optional[str]) -> dict[str, Path]:
    """'02.Kitchen' → {'2': Path(.../02.Kitchen)}"""
    out = {}
    if image_root and Path(image_root).is_dir():
        for p in Path(image_root).iterdir():
            m = re.match(r"^(\d+)", p.name)
            if p.is_dir() and m:
                out[str(int(m.group(1)))] = p
    return out


def _label_filtered_load(raw: list, image_root: Optional[str],
                         mode_filter: Optional[str]) -> list[Environment]:
    folders = _env_folder_map(image_root)
    envs: dict[str, Environment] = {}
    seen = set()
    n_garbage = n_dup = 0
    for rec in raw:
        q = str(rec.get("question") or "").strip()
        a = str(rec.get("answer") or "").strip()
        img = rec.get("image_name")
        if not q or not a or not img:
            continue
        if _GARBAGE.search(q):
            n_garbage += 1
            continue
        if (not _no_mode_filter(mode_filter)
                and str(rec.get("mode", "")).lower() != str(mode_filter).lower()):
            continue
        m = re.match(r"^E-(\d+)-", str(img))
        num = str(int(m.group(1))) if m else "0"
        folder = folders.get(num)
        env = _clean_env(folder.name) if folder else f"env{num}"
        key = (img, normalize_text(q))
        if key in seen:
            n_dup += 1
            continue
        seen.add(key)
        path = str(folder / img) if folder else _resolve_image(img, image_root, env)
        meta = {k: rec[k] for k in ("mode", "action", "target_object", "destination", "image_name")
                if k in rec}
        envs.setdefault(env, Environment(env)).exemplars.append(
            Exemplar(_content_id(env, img, q), env, q, a, path, meta))
    if n_garbage or n_dup:
        print(f"[data] label_filtered: 쓰레기 명령 {n_garbage}개, (image, question) 중복 {n_dup}개 제외")
    return sorted(envs.values(), key=lambda e: e.env_id)


# 2) 범용 파서
def _extract_action_from_answer(text: str) -> str:
    text = (text or "").strip()
    m = re.search(r"<answer>\s*(.+?)\s*</answer>", text, flags=re.DOTALL)
    if m:
        return m.group(1).strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            v = _first(obj, _ACT_KEYS + ["action", "final_action"])
            if v:
                return str(v).strip()
    except Exception:
        pass
    hits = re.findall(
        r"(?:final action|resolved (?:command|action)|resolved|action)\s*[:：]\s*(.+)",
        text, flags=re.IGNORECASE)
    if hits:
        return hits[-1].strip().strip('"')
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    return lines[-1] if lines else ""


def _content_text_and_image(content) -> tuple[str, Optional[str]]:
    if isinstance(content, str):
        return re.sub(r"<image>\s*", "", content).strip(), None
    text, img = [], None
    for c in content or []:
        if not isinstance(c, dict):
            continue
        if c.get("type") == "text":
            text.append(c.get("text", ""))
        elif c.get("type") in ("image", "image_url"):
            v = c.get("image") or c.get("image_url") or c.get("path")
            if isinstance(v, dict):
                v = v.get("url")
            img = img or v
    return " ".join(text).strip(), img


def _parse_chat(rec: dict) -> tuple[str, str, Optional[str], str]:
    msgs = rec.get("messages") or rec.get("conversations") or []
    system, user_text, user_img, answer = "", "", None, ""
    for m in msgs:
        role = m.get("role") or m.get("from")
        content = m.get("content", m.get("value"))
        if role in ("system",):
            system, _ = _content_text_and_image(content)
        elif role in ("user", "human"):
            user_text, user_img = _content_text_and_image(content)
        elif role in ("assistant", "gpt"):
            answer, _ = _content_text_and_image(content)
    m = re.search(r"(?:command|instruction)\s*[:：]\s*[\"“]?(.+?)[\"”]?\s*$",
                  user_text, flags=re.IGNORECASE | re.MULTILINE)
    command = m.group(1).strip() if m else user_text
    return command, _extract_action_from_answer(answer), user_img, system


def _iter_records(raw):
    if isinstance(raw, list):
        for r in raw:
            yield None, r
    elif isinstance(raw, dict):
        # {"Kitchen": [...], "Office": [...]} 형태
        if all(isinstance(v, list) for v in raw.values()):
            for env, recs in raw.items():
                for r in recs:
                    yield env, r
        else:
            for key in ("data", "items", "samples", "examples"):
                if isinstance(raw.get(key), list):
                    for r in raw[key]:
                        yield None, r
                    return


def _generic_load(raw, image_root: Optional[str], mode_filter: Optional[str]) -> list[Environment]:
    envs: dict[str, Environment] = {}
    seen = set()
    for env_key, rec in _iter_records(raw):
        if not isinstance(rec, dict):
            continue
        system = ""
        if "messages" in rec or "conversations" in rec:
            command, action, img, system = _parse_chat(rec)
        else:
            command = _first(rec, _CMD_KEYS) or ""
            action = _first(rec, _ACT_KEYS) or ""
            img = _first(rec, _IMG_KEYS)
        img = img or _first(rec, _IMG_KEYS)

        env = env_key or _first(rec, _ENV_KEYS)
        if not env and img:
            env = Path(str(img)).parent.name
        env = _clean_env(env or "unknown")

        if not _no_mode_filter(mode_filter):
            mode = str(_first(rec, _MODE_KEYS) or "")
            if mode_filter.lower() not in (mode + " " + system).lower():
                continue
        if not command or not action or _GARBAGE.search(str(command)):
            continue

        ex_id = str(rec.get("id") or rec.get("exemplar_id") or _content_id(env, img, str(command)))
        if ex_id in seen:
            continue
        seen.add(ex_id)
        meta = {k: v for k, v in rec.items()
                if k not in ("messages", "conversations") and isinstance(v, (str, int, float, list))}
        envs.setdefault(env, Environment(env)).exemplars.append(
            Exemplar(ex_id, env, str(command).strip(), str(action).strip(),
                     _resolve_image(img, image_root, env), meta))
    return list(envs.values())


def load_environments(json_path: str, image_root: Optional[str] = None,
                      mode_filter: Optional[str] = "all") -> list[Environment]:
    raw = json.load(open(json_path, encoding="utf-8"))
    if _is_label_filtered(raw):
        envs = _label_filtered_load(raw, image_root, mode_filter)
    else:
        envs = _generic_load(raw, image_root, mode_filter)
    envs = [e for e in envs if e.exemplars]
    if not envs:
        raise ValueError(
            "환경을 하나도 읽지 못했습니다. scripts/inspect_data.py 로 JSON 구조를 확인하세요.")
    return envs


# 장면 단위 분할
def _stable_seed(*parts) -> int:
    h = hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:8], 16)


def _scene(x: Exemplar) -> str:
    return x.image_path or x.exemplar_id


def split_environment(env: Environment, n_calib_scenes: int = 10, max_test: int = 0,
                      seed: int = 42, n_dev: int = 0,
                      split: str = "test") -> tuple[list[Exemplar], list[Exemplar]]:
    """
    장면(이미지) 단위로 calibration pool / dev / test를 나눈다.
      - 데이터가 이미지 순으로 정렬돼 있고 이미지 하나에 명령이 여러 개 붙어 있어서,
        앞에서부터 자르면 calibration·test가 소수 장면에 몰리고 장면이 겹친다.
      - calibration pool: 무작위로 고른 서로 다른 장면 n개에서 1개씩. 순서가 고정이라
        K개는 앞에서부터 잘라 쓰고, K=0/1/5/10 ablation에서 test set이 동일하다.
      - dev  : 나머지 명령을 섞은 순서의 앞 n_dev개 (하이퍼파라미터 T, min_info_gain 보정용).
               n_dev=10이면 temperature 보정에 쓴 90개(max_test=10)와 같다.
      - test : dev가 속한 장면을 통째로 뺀 나머지에서 무작위 max_test개 (0이면 전부).
    split="dev"면 (calibration pool, dev)를, "test"면 (calibration pool, test)를 돌려준다.
    """
    rng = random.Random(_stable_seed(seed, env.env_id, "split"))
    scenes: dict[str, list[Exemplar]] = defaultdict(list)
    for x in env.exemplars:
        scenes[x.image_path or x.exemplar_id].append(x)
    keys = sorted(scenes)
    rng.shuffle(keys)
    n_calib = min(n_calib_scenes, max(0, len(keys) - 1))
    calib = [rng.choice(scenes[k]) for k in keys[:n_calib]]
    rest = [x for k in keys[n_calib:] for x in scenes[k]]
    rng.shuffle(rest)
    dev = rest[:n_dev] if n_dev > 0 else []
    if split == "dev":
        out = dev
    else:
        dev_scenes = {_scene(x) for x in dev}
        out = [x for x in rest[len(dev):] if _scene(x) not in dev_scenes]
    if max_test and max_test > 0:
        out = out[:max_test]
    return calib, out


# 후보 action 생성 (L0: literal candidate set)
def _uniq(actions) -> list[str]:
    seen, out = set(), []
    for a in actions:
        n = normalize_text(a)
        if n and n not in seen:
            seen.add(n)
            out.append(a)
    return out


def build_candidates(query: Exemplar, target_env: Environment,
                     source_envs: list[Environment], n_distractors: int = 5,
                     source: str = "same_env", seed: int = 42) -> list[str]:
    """
    정답 + 방해 후보.
      same_env : 대상 환경의 행동 공간에서 고르되, 정답과 대상·목적지 중 하나만 공유하는
                 '어려운' 후보(같은 물체를 다른 곳에 / 다른 물체를 같은 곳에)를 먼저 채운다.
                 이 데이터는 이미지당 정답이 1개뿐이라 '같은 장면의 다른 행동'은 존재하지 않는다.
      cross_env: 다른 환경에서만 고름 (쉬움)
      mixed    : 절반씩
    정답과 (동사·대상·관계·목적지) 수준에서 사실상 같은 행동('onto the tray' vs 'onto the black
    tray')은 방해 후보에서 빼고, 방해 후보끼리도 중복을 없앤다.
    query.exemplar_id 기반 시드라 모드/threshold가 달라도 후보 구성이 동일하다.
    """
    rng = random.Random(_stable_seed(seed, query.exemplar_id))
    gold = query.resolved_action
    g = parse_action(gold)
    chosen: list[str] = []

    def take(actions, limit):
        for a in actions:
            if len(chosen) >= limit:
                return
            if same_elements(a, gold) or any(same_elements(a, c) for c in chosen):
                continue
            chosen.append(a)

    same_env = _uniq(x.resolved_action for x in target_env.exemplars
                     if not x.image_path or x.image_path != query.image_path)
    cross = _uniq(x.resolved_action for e in source_envs for x in e.exemplars)
    rng.shuffle(same_env)
    rng.shuffle(cross)

    def shares_one(a: str) -> bool:
        e = parse_action(a)
        return phrase_same(e.target, g.target) != phrase_same(e.destination, g.destination)

    hard = [a for a in same_env if shares_one(a)]
    if source == "cross_env":
        take(cross, n_distractors)
    elif source == "mixed":
        take(hard + same_env, n_distractors // 2)
        take(cross, n_distractors)
    else:
        take(hard, n_distractors)
        take(same_env, n_distractors)
        take(cross, n_distractors)

    cands = [gold] + chosen
    rng.shuffle(cands)
    return cands
