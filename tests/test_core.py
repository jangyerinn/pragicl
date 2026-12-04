"""모델 없이 돌아가는 단위 테스트.  python tests/test_core.py"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pragicl.ambiguity import rule_tags  # noqa: E402
from pragicl.data import Environment, Exemplar, build_candidates, split_environment  # noqa: E402
from pragicl.metrics import aggregate, element_score, full_match  # noqa: E402
from pragicl.multiturn import belief_update, detect_slot, expected_info_gain  # noqa: E402
from pragicl.prior import compute_pragmatic_prior, prior_similarity  # noqa: E402
from pragicl.retrieval import rank_environments  # noqa: E402
from pragicl.rsa import combine, l1_distribution, logp_distribution, margin  # noqa: E402
from pragicl.text_utils import parse_action, phrase_same, same_elements  # noqa: E402


def test_parse_action():
    e = parse_action("Pick up the ketchup and move it onto the black tray.")
    assert (e.target, e.relation, e.destination) == ("ketchup", "onto", "black tray"), e
    e = parse_action("Move the plate to the sink")
    assert (e.target, e.destination) == ("plate", "sink"), e
    e = parse_action("Pick up the salt and move it in front of the frying pan.")
    assert e.relation == "in front of" and e.destination == "frying pan", e
    e = parse_action("Hang the duct tape lying on the desk on the hook")
    assert e.target.startswith("duct tape") and "hook" in e.destination, e


def test_phrase_same():
    assert phrase_same("black tray", "tray")
    assert not phrase_same("chocolate chips", "potato chips")
    assert same_elements("Pick up the ketchup and move it onto the black tray.",
                         "Pick up the ketchup and move it onto the tray.")
    assert not same_elements("Pick up the ketchup and move it onto the tray.",
                             "Pick up the ketchup and move it in front of the tray.")


def test_rule_tags():
    assert "pronoun_ambiguity" in rule_tags("Put it there")
    assert "destination_omission" in rule_tags("Put it there")
    assert "destination_omission" in rule_tags("Move the mayonnaise up there")
    assert "pronoun_ambiguity" not in rule_tags("Pick up the ketchup and move it onto the tray")
    assert "object_omission" in rule_tags("Clean up")
    assert "indirect_instruction" in rule_tags("The table is messy")
    assert "pronoun_ambiguity" in rule_tags("그거 저기 치워줘")
    assert "destination_omission" in rule_tags("그거 저기 치워줘")
    assert rule_tags("Move the cup onto the shelf") == set()
    # 데이터에 맞춘 유형
    t = rule_tags("Move the white seasoning onto the tray")
    assert {"attribute_reference", "category_reference"} <= t, t
    assert "pronoun_ambiguity" not in rule_tags("Put that white seasoning on top of the tray")
    assert rule_tags("ketchup on top of the black tray") == {"verb_omission"}
    t = rule_tags("Pull the one in front and open it")
    assert {"pronoun_ambiguity", "spatial_reference"} <= t, t
    assert "indirect_instruction" in rule_tags("The Red Bull needs to go to the right side of the counter")


def test_element_score():
    gold = "Pick up the ketchup and move it onto the black tray."
    assert element_score(gold, gold)["total"] == 1.0
    assert element_score("Pick up the ketchup and move it to the sink.", gold)["total"] == 0.5
    assert element_score("Move the cup onto the black tray", gold)["total"] == 0.5
    assert full_match("pick up the ketchup and move it onto the black tray", gold)
    # 중심어가 같아도 수식어가 다르면 다른 대상
    assert element_score("Move the chocolate chips into the basket",
                         "Move the potato chips into the basket")["total"] == 0.5


def _env(n_scenes=8, per=3, name="Kitchen"):
    objs = ["salt", "ketchup", "mayonnaise", "cup", "plate", "kiwi", "milk", "spoon"]
    dests = ["black tray", "sink", "basket", "frying pan"]
    exs = []
    for s in range(n_scenes):
        act = f"Pick up the {objs[s % 8]} and move it onto the {dests[s % 4]}."
        for j in range(per):
            exs.append(Exemplar(f"{name}_{s}_{j}", name, f"cmd {s} {j}", act, f"/img/{name}_{s}.png"))
    return Environment(name, exs)


def test_split_and_candidates():
    e = _env()
    calib, test = split_environment(e, n_calib_scenes=3, max_test=0, seed=1)
    assert len(calib) == 3 and len({x.image_path for x in calib}) == 3
    assert not ({x.image_path for x in calib} & {x.image_path for x in test})
    assert len(test) == (8 - 3) * 3
    # 같은 시드 → 같은 분할
    assert [x.exemplar_id for x in split_environment(e, 3, 0, 1)[1]] == [x.exemplar_id for x in test]
    # 후보: 정답 포함, 정답과 사실상 같은 행동은 없음
    q = Exemplar("q", "Kitchen", "Move the salt up there",
                 "Pick up the salt and move it onto the black tray.", "/img/q.png")
    e.exemplars.append(Exemplar("dup", "Kitchen", "x", "Pick up the salt and move it onto the tray.",
                                "/img/dup.png"))
    c = build_candidates(q, e, [], n_distractors=5)
    assert q.resolved_action in c and len(c) == 6
    others = [a for a in c if a != q.resolved_action]
    assert not any(same_elements(a, q.resolved_action) for a in others)
    assert len({a for a in others}) == len(others)


def test_belief_math():
    b = np.array([0.4, 0.35, 0.25])
    lik = np.array([0.9, 0.1, 0.5])
    post = belief_update(b, lik, p_answer_yes=0.95, weight=1.0)
    assert abs(post.sum() - 1) < 1e-9 and post[0] > b[0] and post[1] < b[1]
    same = belief_update(b, np.full(3, 0.7), 0.9, 1.0)
    assert np.allclose(same, b)
    x = b.copy()
    for _ in range(200):
        x = belief_update(x, lik, 0.99, 1.0)
    assert abs(x.sum() - 1) < 1e-9 and np.all(np.isfinite(x))
    assert expected_info_gain(b, lik) > expected_info_gain(b, np.full(3, 0.7))
    assert expected_info_gain(np.array([0.5, 0.5]), np.array([1.0, 0.0])) <= math.log(2) + 1e-6


def test_slot_detector():
    c = ["Pick up the cup and move it onto the shelf.", "Pick up the cup and move it into the sink.",
         "Pick up the plate and move it onto the shelf."]
    s, _ = detect_slot(c, np.array([0.4, 0.38, 0.22]), set(), [])
    assert s == "destination", s
    s, _ = detect_slot(c, np.array([0.4, 0.22, 0.38]), set(), ["pronoun_ambiguity"])
    assert s == "reference", s
    s, _ = detect_slot(c, np.array([0.4, 0.22, 0.38]), set(), ["attribute_reference"])
    assert s == "reference", s


def test_scoring_and_prior():
    p = logp_distribution([(-2.0, 4), (-8.0, 4), (-3.0, 2)])
    assert abs(p.sum() - 1) < 1e-9 and np.argmax(p) == 0
    q = combine(p, np.array([0.2, 0.3, 0.5]), 0.95)
    assert abs(q.sum() - 1) < 1e-9
    assert margin([0.5, 0.3, 0.2]) == 0.2
    # S1이 L0와 반대 방향이면 순위가 바뀔 수 있어야 함
    l0 = [(-2.0, 4), (-2.4, 4)]
    s1 = [(-9.0, 5), (-3.0, 5)]
    assert np.argmax(l1_distribution(l0, None)) == 0
    assert np.argmax(l1_distribution(l0, s1, 0.5)) == 1
    # temperature가 크면 margin이 줄어든다
    assert margin(logp_distribution(l0, temperature=4.0)) < margin(logp_distribution(l0))

    class E:
        def __init__(self, c, a):
            self.command, self.resolved_action = c, a
    pa = compute_pragmatic_prior([E("Put it there", "Pick up the cup and move it onto the shelf"),
                                  E("Clean up", "Wipe the table")])
    pb = compute_pragmatic_prior([E("Move the cup onto the shelf", "Pick up the cup and move it onto the shelf")])
    assert pa["p_pronoun"] == 0.5 and abs(sum(pa["p_task"].values()) - 1) < 1e-9
    assert abs(prior_similarity(pa, pa) - 1) < 1e-9 and prior_similarity(pa, pb) < 1
    # unlabeled(calibration) prior는 p_task 없이도 비교 가능
    pu = compute_pragmatic_prior([E("Put it there", "")], use_labels=False, smoothing=1.0)
    assert "p_task" not in pu and 0 < pu["p_pronoun"] < 1
    assert 0 <= prior_similarity(pu, pa) <= 1


def test_rank_environments():
    src = {"A": np.array([1.0, 0.0]), "B": np.array([0.0, 1.0])}
    t = np.array([0.9, 0.1]) / np.linalg.norm([0.9, 0.1])
    assert rank_environments(t, src)[0][0] == "A"
    # 통계 prior가 B를 강하게 지지하면 순위가 바뀐다
    r = rank_environments(t, src, stat_sims={"A": 0.1, "B": 0.9}, stat_weight=0.6)
    assert r[0][0] == "B"


def test_prompts_and_metrics():
    from pragicl import prompts
    q = prompts.speaker_question_prompt(None, "Put it there", "a", "b", "object", 2)
    a = prompts.speaker_answer_prompt(None, "Put it there", "Is it the cup?")
    assert "None" not in q + a
    ctx = [("Move the salt up there", "Pick up the salt and move it onto the tray.")]
    assert "Move the salt up there" in prompts.speaker_question_prompt(ctx, "x", "a", "b", "object", 2)
    ctxt, tgt = prompts.s1_pair("Pick up the salt", "Move it")
    assert ctxt.endswith("Command:") and tgt == " Move it"
    recs = [{"env": "K", "fm": 1.0, "es": 1.0, "es_target": .5, "es_dest": .5, "single_fm": 0.0,
             "mt_entered": True, "mt_turns": 1, "mt_margin_init": 0.1, "mt_margin_final": 0.5,
             "mt_entropy_init": 1.0, "mt_entropy_final": 0.5},
            {"env": "K", "fm": 1.0, "es": 1.0, "es_target": .5, "es_dest": .5, "single_fm": 1.0,
             "mt_entered": True, "mt_turns": 1, "mt_margin_init": 0.1, "mt_margin_final": 0.05,
             "mt_entropy_init": 1.0, "mt_entropy_final": 1.0}]
    o = aggregate(recs)
    assert o["executable_recovery_rate"] == 1.0 and o["entered_single_fm"] == 0.5
    assert "executability" not in o


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
    print("all passed")
