"""Join confirmed observation, optional checked analysis and player-reported action."""

import copy
import hashlib
import json
import re
import os
import uuid
from pathlib import Path

from ..core.errors import ValidationError, StorageError
from ..core.models import DecisionPoint
from ..vision.schema import summarize_observation
from ..vision.images import prepare_image, ImageInputError


def action_from_indices(payload, action):
    if not isinstance(action, dict) or set(action) != {"action_type", "card_index", "target_index"}:
        raise ValidationError("操作字段应为动作类型、手牌位置与敌人目标")
    kind = action["action_type"]; index = action["card_index"]; target = action["target_index"]
    if kind == "end_turn":
        if index is not None or target is not None: raise ValidationError("结束回合不应包含手牌或敌人目标")
        return {"action_type": "end_turn"}
    if kind != "play_card": raise ValidationError("当前记录入口仅支持出牌或结束回合，其他操作可写备注")
    hand = payload["hand"] or []; enemies = payload["enemies"] or []
    if type(index) is not int or not 0 <= index < len(hand): raise ValidationError("请选择当前局面中的手牌位置")
    if target is not None and (type(target) is not int or not 0 <= target < len(enemies)):
        raise ValidationError("敌人目标超出当前局面范围")
    card = hand[index]
    result = {"action_type": kind, "card_index": index, "target_index": target,
              "card_name": card["name"], "energy_cost": card["cost"] if type(card["cost"]) is int else None,
              "observed_cost": card["cost"], "target_name": enemies[target]["name"] if target is not None else None}
    return result


class DecisionRecordService:
    def __init__(self, observations, analyses, sessions):
        self.observations = observations; self.analyses = analyses; self.sessions = sessions

    def _image_evidence(self, confirmed, run_id, record_id):
        source=confirmed["source"]; image_path=source.get("image_path")
        if not image_path:return {"path":None,"note":"手工局面没有来源图片"}
        try:frame=prepare_image(image_path)
        except ImageInputError:return {"path":None,"source_path":image_path,"note":"原图当前不可读，保留局面与来源路径"}
        expected=(source.get("image") or {}).get("submitted_sha256")
        if expected and expected!=frame.sha256:
            return {"path":None,"source_path":image_path,"note":"来源图片已变化，未将其作为本记录的原图"}
        path=self.sessions.store.run_dir(run_id)/"evidence"/(record_id+".png")
        temp=path.with_suffix(".%s.tmp"%uuid.uuid4().hex)
        try:
            path.parent.mkdir(parents=True,exist_ok=True)
            if not path.exists():
                temp.write_bytes(frame.png);os.replace(temp,path)
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            if digest!=frame.sha256:raise StorageError("该记录的已保存原图不同，请核对后重试")
        except OSError as exc:raise StorageError("保存记录原图失败，尚未写入决策，可用相同输入重试") from exc
        finally:
            if temp.exists():temp.unlink()
        return {"path":str(path),"sha256":frame.sha256,"source_path":image_path}

    def save(self, observation_id, revision, run_id, turn, action=None, result=None, analysis_id=None, adopt=False):
        if type(revision) is not int or type(turn) is not int or turn < 1 or turn > 1_000_000:
            raise ValidationError("请填写有效回合数，未知回合不能自动当作第1回合")
        if type(adopt) is not bool: raise ValidationError("采用建议标记不正确")
        if not isinstance(run_id, str) or not re.fullmatch(r"run-[A-Za-z0-9_-]{1,64}", run_id):
            raise ValidationError("请先选择或新建要保存的对局")
        confirmed = self.observations.confirmed_input(observation_id)
        if confirmed["revision"] != revision: raise ValidationError("局面版本已改变，请刷新后再记录")
        if confirmed["run_id"] and confirmed["run_id"] != run_id:
            raise ValidationError("该局面属于另一对局，不能随当前下拉框改写归属")
        self.sessions.get_run(run_id)
        result = copy.deepcopy({} if result is None else result)
        if not isinstance(result, dict) or set(result)-{"hp_delta", "enemy_hp_delta", "note"}:
            raise ValidationError("结果字段只支持玩家血量变化、目标敌人血量变化和备注")
        for key in ("hp_delta", "enemy_hp_delta"):
            if key in result and (type(result[key]) is not int or not -1_000_000 <= result[key] <= 1_000_000):
                raise ValidationError("血量变化应为整数，未知时留空")
        if "note" in result and (not isinstance(result["note"],str) or len(result["note"])>2000):
            raise ValidationError("备注不能超过2000字")
        job = self.analyses.snapshot(analysis_id) if analysis_id else None
        if job and (job["observation_id"] != observation_id or job["observation_revision"] != revision):
            raise ValidationError("分析与当前局面不属于同一任务版本")
        if job and job["state"] in ("queued","running"):
            raise ValidationError("分析仍在进行，请等待或取消后再记录")
        suggestion = None
        if job and job["state"] == "succeeded" and job["proposal"] and job["proposal"]["action"] in ("play_card","end_turn"):
            proposal = job["proposal"]
            suggestion = action_from_indices(confirmed["payload"], {"action_type":proposal["action"],
                "card_index":proposal["card_index"], "target_index":proposal["target_index"]})
        if adopt and suggestion is None: raise ValidationError("本次没有通过检查的建议，请如实填写自己的操作")
        actual = copy.deepcopy(suggestion) if adopt else action_from_indices(confirmed["payload"], action)
        if "enemy_hp_delta" in result:
            if type(actual.get("target_index")) is not int:
                raise ValidationError("填写目标敌人血量变化时，请明确单体敌人；全体变化暂写备注")
            result["target_index"] = actual["target_index"]
        submission = {"observation_id":observation_id,"revision":revision,"run_id":run_id,"turn":turn,
                      "actual":actual,"result":result,"analysis_id":analysis_id,"adopt":adopt}
        digest = hashlib.sha256(json.dumps(submission,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
        record_id="dp-observation-"+hashlib.sha256((observation_id+":"+str(revision)).encode()).hexdigest()[:32]
        integration = {"contract_version":"decision-integration-1", "submission_fingerprint":digest,
                       "observation":confirmed, "analysis":job, "player_reported":True,
                       "comparison_applicable":suggestion is not None,"image_evidence":self._image_evidence(confirmed,run_id,record_id)}
        point = DecisionPoint(dp_id=record_id,
            run_id=run_id,turn=turn,seq=1,state_summary=summarize_observation(confirmed["payload"], game=confirmed["game"]),
            suggestion_action=suggestion, suggestion_reason=(job or {}).get("proposal",{}).get("reason","") if suggestion else "本次无可比较建议",
            player_action=actual,confidence=0.0,guardrail={"verdict":"checked_basic" if suggestion else "not_applicable",
                "reason":"仅复用建议的基础检查；实际操作由玩家填写，不代表已执行或完整合法"},
            model_meta={"source":"visual_analysis" if suggestion else "manual_observation", "analysis_id":analysis_id,
                "latency_ms":(job or {}).get("elapsed_ms",0),"cost":((job or {}).get("cost") or {}).get("cost_total_yuan",0)},
            result=result,integration=integration)
        point.is_consistent = point.check_consistency()
        saved,reused = self.sessions.store.append_integrated_once(point)
        return {"ok":True,"reused":reused,"decision":saved.to_dict(),"run_id":run_id,
                "message":"已保存过，未重复写入" if reused else "决策记录已保存"}
