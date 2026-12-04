"""모든 프롬프트를 한 곳에 모아 둔다 (실험 중 문구 수정이 쉽도록)."""
from __future__ import annotations

ICL_SYSTEM = (
    "You are a service robot that turns an ambiguous natural-language command into one "
    "explicit, executable action. People in different environments phrase requests "
    "differently and leave out different information. Use the scene image and the "
    "conventions shown in the examples to infer what the speaker most likely intends."
)


def _examples_block(c, env_name, positives, negatives, image_of, show_negatives=True):
    if positives:
        c.append({"type": "text", "text": f"Examples from a similar environment ({env_name}):"})
    for i, ex in enumerate(positives, 1):
        img = image_of(ex)
        if img is not None:
            c.append({"type": "image", "image": img})
        c.append({"type": "text", "text": f"Example {i}\nCommand: {ex.command}\nAction: {ex.resolved_action}"})
    if not show_negatives:
        return
    for ex in negatives:
        img = image_of(ex)
        if img is not None:
            c.append({"type": "image", "image": img})
        c.append({"type": "text", "text": (
            "Contrast example (similar wording, different situation)\n"
            f"Command: {ex.command}\nAction: {ex.resolved_action}\n"
            "Note: similar words can call for a different action when the scene differs.")})


def icl_content(env_name, positives, negatives, query_image, query_command,
                candidates, image_of, grounding_text: str = ""):
    """
    L0 / literal listener 채점용: P(action | 장면, 명령, 예시).
    image_of(ex) → PIL.Image | None
    """
    c = []
    _examples_block(c, env_name, positives, negatives, image_of)
    c.append({"type": "text", "text": "Current scene:"})
    if query_image is not None:
        c.append({"type": "image", "image": query_image})
    if grounding_text:
        c.append({"type": "text", "text": grounding_text})
    cand_text = "\n".join(f"- {a}" for a in candidates)
    c.append({"type": "text", "text": (
        f"Command: {query_command}\nCandidate actions:\n{cand_text}\n"
        "Reply with the single intended action, copied exactly from the candidates.")})
    return c


# S1 (pragmatic speaker)
S1_SYSTEM = (
    "You model how people in a given environment phrase requests to a service robot. "
    "Given the scene and the action the person wants, you write the command they would "
    "actually say, following the phrasing conventions shown in the examples."
)


def s1_content(env_name, positives, query_image, image_of, grounding_text: str = ""):
    """
    S1: P(명령 u | 의도 행동 a, 장면, 예시). 각 후보가 주어졌을 때 해당 명령이 발화될 가능성.
    assistant 응답 'Action: <a>\\nCommand: <u>'에서
    u 토큰만 채점한다 (s1_pair).
    """
    c = []
    if positives:
        c.append({"type": "text", "text": f"How people phrase requests in a similar environment ({env_name}):"})
    for ex in positives:
        img = image_of(ex)
        if img is not None:
            c.append({"type": "image", "image": img})
        c.append({"type": "text", "text": f"Action: {ex.resolved_action}\nCommand: {ex.command}"})
    c.append({"type": "text", "text": "Current scene:"})
    if query_image is not None:
        c.append({"type": "image", "image": query_image})
    if grounding_text:
        c.append({"type": "text", "text": grounding_text})
    c.append({"type": "text", "text": (
        "Write the intended action, then the command this person would most likely say for it, "
        "in the format:\nAction: <action>\nCommand: <command>")})
    return c


def s1_pair(candidate: str, command: str) -> tuple[str, str]:
    return f"Action: {candidate}\nCommand:", f" {command}"


# Multi-turn
SLOT_HINT = {
    "object": "which object should be manipulated",
    "reference": "what the pronoun or vague reference in the command points to",
    "destination": "where the object should be placed",
    "action": "what kind of action is intended",
    "task_category": "what kind of task the speaker wants done",
}


def _context_block(context):
    """
    context: 검색된 예시 [(command, action), ...] 또는 None.
    target 환경 이름은 넣지 않는다 (미학습 환경 가정). 두 조건 모두 자기 retrieval 결과만 넣는다.
    """
    if not context:
        return ""
    lines = "\n".join(f'  - "{c}" → {a}' for c, a in context)
    return f"How people phrased requests in similar situations:\n{lines}\n"


def speaker_question_prompt(context, command, top1, top2, slot, n):
    """S1: 두 후보를 가르는 Yes/No 질문 n개 생성."""
    return (
        f"{_context_block(context)}"
        "A robot received an ambiguous command.\n"
        f'Command: "{command}"\n'
        f"Two remaining interpretations:\n  A) {top1}\n  B) {top2}\n"
        f"The uncertain part is {SLOT_HINT.get(slot, slot)}.\n"
        f"Write {n} different yes/no questions whose answer would tell A and B apart. "
        "Each question must be answerable with only Yes or No, mention only ONE option "
        "(never 'A or B?'), and be about the speaker's intended meaning.\n"
        "Output one question per line, nothing else."
    )


def listener_likelihood_prompt(command, candidate, question):
    """L1 likelihood: 후보 c를 정답으로 가정했을 때 질문의 답이 Yes일 확률."""
    return (
        f'A user told a robot: "{command}"\n'
        f"Suppose the intended action is: \"{candidate}\"\n"
        f"Question: {question}\n"
        "Under that assumption, is the answer Yes or No? Answer with one word."
    )


def speaker_answer_prompt(context, command, question, top1=None, top2=None):
    """멀티턴 응답: 장면 + 같은 환경 관습 예시 + 남은 두 해석을 보고 화자 의도를 추정한 답."""
    interp = (f"The robot is unsure between:\n  A) {top1}\n  B) {top2}\n"
              if top1 and top2 else "")
    return (
        f"{_context_block(context)}"
        f"Look at the scene. Someone said: \"{command}\"\n{interp}"
        f"Question: {question}\n"
        "Considering how people phrase requests in this kind of place and what the speaker most "
        "likely meant, answer Yes or No. Answer with one word."
    )


def evidence_prompt(context, command, slot):
    """(answer_mode="evidence") 후보 목록을 보여주지 않고, 장면을 보고 화자가 가리킨 것을 문장으로 묘사.
    Yes/No 1비트 대신 묘사 문장을 전달한다."""
    return (
        f"{_context_block(context)}"
        f'Look at the scene. Someone told a robot: "{command}"\n'
        f"Focus on {SLOT_HINT.get(slot, slot)}.\n"
        "In ONE short sentence, describe what the speaker most likely means, using what you can "
        "see: name it and give its color, shape and position in the scene."
    )


def evidence_likelihood_prompt(command, candidate, evidence):
    return (
        f'A user told a robot: "{command}"\n'
        f"An observer looking at the scene says the user means: {evidence}\n"
        f'Candidate action: "{candidate}"\n'
        "Is this candidate action consistent with the observer's description? "
        "Answer Yes or No with one word."
    )


# Self-clarification (장면 질문 생성, 장면 기반 자답, 재갱신)
def scene_question_prompt(command, top1, top2, n):
    return (
        f'A robot received the command: "{command}"\n'
        f"Two interpretations remain:\n  A) {top1}\n  B) {top2}\n"
        f"Write {n} different yes/no questions about the scene AS IT IS NOW, before the robot "
        "acts (whether an object is present, where it currently is, or what state it is in), "
        "whose answer, read from the image alone, would help tell A and B apart. Each question "
        "must mention only ONE object (never 'X or Y?'). Do not ask about the speaker's "
        "intention or about where things should go.\n"
        "Output one question per line, nothing else."
    )


def scene_answer_prompt(question):
    return (
        "Look ONLY at this image and answer objectively.\n"
        f"Question: {question}\nAnswer Yes or No with one word."
    )


def scene_likelihood_prompt(candidate, question):
    """후보 c가 이 장면에서 의도된(실행 가능한) 행동이라면 장면 질문의 답이 Yes일 확률."""
    return (
        f'A robot is about to execute: "{candidate}"\n'
        "Assume this action is the correct one and can be carried out in the current scene.\n"
        f"Question about the scene: {question}\n"
        "Under that assumption, is the answer Yes or No? Answer with one word."
    )


def feasibility_prompt(command, candidate):
    """(self_clar_mode="feasibility") 후보 c가 이 장면에서 실행 가능한지 직접 묻는다."""
    return (
        f'A user told a robot: "{command}"\n'
        f'Candidate action: "{candidate}"\n'
        "Look ONLY at this image. Is this candidate action executable in this scene, i.e. "
        "are the object to move and the place to put it both actually visible? "
        "Answer Yes or No with one word."
    )
