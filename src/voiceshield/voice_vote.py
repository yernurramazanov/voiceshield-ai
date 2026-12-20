"""Two voice models vote: the team's model has 51% of the vote, the open model 49%.

The raw scores are not comparable (the team model's threshold is 0.49, the open one's 0.67), so each is first
put on a common scale where 0.25 is the start of that model's "not sure" range and 0.5 is its threshold. The
result is the weighted mean, read on the same scale. A model far from 0.5 is sure and pulls the result its
way, so the surer model wins; if both are equally sure of opposite answers, the team model's 51% decides.

The weights are the team's choice and were not tuned on data.
"""

from __future__ import annotations

TEAM_WEIGHT = 0.51
NOT_SURE_FROM, THRESHOLD = 0.25, 0.5


def common_scale(score: float, not_sure_from: float, threshold: float) -> float:
    if score < not_sure_from:
        return NOT_SURE_FROM * score / not_sure_from
    if score < threshold:
        return NOT_SURE_FROM + (THRESHOLD - NOT_SURE_FROM) * (score - not_sure_from) / (threshold - not_sure_from)
    return THRESHOLD + (1 - THRESHOLD) * (score - threshold) / (1 - threshold)


def label_for(score: float) -> str:
    return "possible_synthetic" if score >= THRESHOLD else "not_sure" if score >= NOT_SURE_FROM else "more_likely_bona_fide"


def vote(team: float, open_: float) -> float:
    """Both arguments are on the common scale."""
    return round(TEAM_WEIGHT * team + (1 - TEAM_WEIGHT) * open_, 4)


class VotingVoiceDetector:
    """Same result format as the single models, plus ``votes`` with each model's own answer."""

    def __init__(self, team=None, open_=None):
        if team is None:
            from .voice_model import VOTE_HEAD, TeamVoiceDetector
            team = TeamVoiceDetector(VOTE_HEAD)
        if open_ is None:
            from .open_voice_model import OpenVoiceDetector
            open_ = OpenVoiceDetector(single_window=True)  # 2-3 times faster; checked in scripts/compare_team_and_open.py
        self.team, self.open = team, open_

    def load(self) -> None:
        """Load both models; with one of them missing the other still answers."""
        failures = []
        for name, start in (("team", lambda: self.team.encoder), ("open", self.open.load)):
            try:
                start()
            except Exception as exc:
                failures.append(f"{name}: {type(exc).__name__}: {exc}")
        if len(failures) == 2:
            raise RuntimeError("; ".join(failures))
        if failures:
            print(f"Only one voice model will answer ({failures[0]})")

    def analyze_telegram_audio(self, audio: bytes) -> dict[str, object]:
        votes, failure = {}, None
        for name, detector in (("team", self.team), ("open", self.open)):
            try:
                result = detector.analyze_telegram_audio(audio)
            except Exception as exc:
                failure = exc
                continue
            if isinstance(result.get("score"), (float, int)):
                low, threshold = (self.team.head["not_sure_from"], self.team.head["threshold"]) if name == "team" else (self.open.not_sure_from, self.open.threshold)
                votes[name] = round(common_scale(float(result["score"]), low, threshold), 4)
        if not votes:
            if failure is not None:
                raise failure
            return {"label": "uncertain", "score": None, "windows": 0}
        score = vote(votes["team"], votes["open"]) if len(votes) == 2 else next(iter(votes.values()))
        return {"label": label_for(score), "score": score, "model": "team-open-vote", "votes": votes}
