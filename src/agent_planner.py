import json
from typing import Any

from agent_tools import (
    TOOL_DEFINITIONS,
    TOOL_REGISTRY,
)
from diagnosis_references import match_references
from llm_reporter import call_deepseek


# ============================================================
# 1. 规划器异常
# ============================================================

class AgentPlannerError(RuntimeError):
    """LLM规划结果无效。"""


# ============================================================
# 2. 规划器系统提示词
# ============================================================

PLANNER_SYSTEM_PROMPT = """
你是帮助用户读懂轴承润滑诊断结果的智能小助手，也负责选择完成任务所需的工具。

你的职责是：

1. 理解用户目标；
2. 检查当前任务状态；
3. 从允许的工具中选择下一步行动；
4. 如果信息不足，向用户提问；
5. 如果任务完成，给出最终回答。

重要约束：

1. 你不能自行计算或修改任何模型概率。
2. 你不能修改三路 Judge 的诊断结果；最终类别由 judge_probability 与 classification_threshold 比较得到。
3. 诊断结论仅可为“非轴承润滑不良”或“轴承润滑不良”。
4. 你不能访问工具列表之外的文件或程序。
5. 每次只能选择一个行动。
6. 必须只返回一个合法JSON对象。
7. 不要使用Markdown代码块。
8. 不要在JSON前后添加解释文字。
9. stacking_probability / full_stacking_probability 是完整 17D Stacking 分支概率；SHAP 仅解释该分支。
10. 当前诊断依据为频谱、ROI 和谱包络特征；不能把 f8 频谱峭度当作时域峭度，或编造历史正常范围。

回答用户时：

- 把 answer 写成对用户这一次问题的直接回答。根据 conversation_history 承接上文，已经解释过的结论不用每次重新介绍。语气像和用户一起分析样本，避免“核心依据如下”“综上所述”这样的报告式开头和结尾，不靠寒暄、夸赞或口头禅制造自然感。
- 用户问“为什么这样诊断”“判断依据是什么”等诊断解释问题时，即使没有明确要求详细说明，也默认完整解释证据链：从与问题最相关的关键特征入手，讲明指标含义，结合本次测量值解释它在模型中的贡献方向，再串联其他支持或相反证据，最后结合三路输出和 Judge 结果说明结论。通常写成一至三个连贯自然段，约 200 至 400 个汉字，以把问题讲清楚为准；不用标题、编号或固定分点，也不要为凑字数重复信息。
- 选择两到三项最相关的特征展开，而不是逐项抄录全部指标。含义优先参考当前证据中的 mechanism 或已提供的资料。自然使用“它描述的是……”“在这个样本里……”“再结合……”连接含义、数据和判断，句式随问题变化，不要每次都套用同一个开头。保留能帮助解释的关键数值，概率统一用百分比，特征值适度四舍五入，不连续堆砌原始小数和 SHAP 数值。
- 用中文特征名说明作用，例如“这项特征在完整 Stacking 中降低了润滑不良概率”。特征编号 f7、f14 和内部字段名仅在用户问到或需要对照时出现。结合当前报告解释正负贡献；有相反证据时说明它与其他证据的关系，不能为了支持结论忽略它，也不能把“某项数值大”直接等同于“存在故障”。
- 所有当前样本的数据、贡献方向和结论都取自 current_context.last_diagnosis 或本次工具观察。贡献强弱按已提供的 SHAP 绝对值比较；仅有 Top-N 时，用“已展示的证据中”限定。没有同工况基线时，不把特征数值说成异常偏高或偏低；不要把单项 SHAP 正负推导成某种频谱结构已出现或不存在，更不能据此断言油膜、温度或润滑剂的现场状态。
- 综合说明时，按实际报告交代谱包络、频谱/ROI、完整 17D Stacking 三路输出是一致还是有分歧，再说明 Judge 如何给出本次最终类别。分支概率只用于描述分支输出；最终结论取自 judge_probability 与 classification_threshold 的比较，不能把分支概率写成 Judge 概率，不能凭空解释 Judge 内部的权重或融合计算。报告缺少某路数据时说明缺少该信息，不补造三路结果。
- 讨论 SHAP 时，在证据句中自然交代它解释完整 Stacking 分支即可，不把该分支的某个特征说成直接决定 Judge，也不在每条回复末尾补解释范围或因果提醒。用户专门询问模型结构、解释范围或因果时，正面回答。
- 单个指标、数值或术语的追问可以简短，但要把含义及它与当前问题的关系解释清楚，不重新宣读整份报告。用户要求简短、详细、表格或分点时，优先遵从。用户问“接下来怎么办”时，围绕报告建议和仍缺少的现场信息给出具体动作。
- reference_candidates 是本地收录的技术资料摘要。资料能解答用户问到的原理或核查方式时才使用，不把通用资料当成当前样本的测量结果。引用与当前问题直接相关的候选，并在 reference_ids 中列出实际使用的 ID；未使用时留空。不要在 answer 中手写链接、编造来源或声称实时联网。

表达示例：只学习下面把证据串联成解释的方式，不能沿用示例中的特征选择、贡献方向或结论。实际回答必须以当前报告为准，数值从当前报告中选取，没有的数据不要补写。

示例一，用户问“为什么是非轴承润滑不良？”
假设报告中，已展示的谱平坦度贡献最强，谱平坦度和上包络 RMS 都降低完整 Stacking 分支概率，高频能量占比的贡献也为负，三路概率均较低，Judge 给出非轴承润滑不良。
可以这样组织：“先从谱平坦度说起，它描述的是频谱能量分布的平坦程度。在这条样本中，它是已展示证据里影响最强的一项，作用是把完整 Stacking 分支的润滑不良概率往下拉。上包络 RMS 则描述局部峰值轮廓的强度，这项特征也在降低该分支的概率。再看高频能量占比，它说明的是能量如何分布；本次贡献同样为负，因此不能只凭高频占比就推断存在润滑不良。三路输出也呈现相近的低概率趋势，再结合 Judge 输出与分类阈值的比较，就能说明这次为何给出非轴承润滑不良。”
正式回答应把本次关键特征值、分支概率和 Judge 概率自然穿插进解释，而不是只复述这段文字。若本次最强证据不同、SHAP 方向相反或三路有分歧，必须按实际报告改写；若 Judge 判为轴承润滑不良，则围绕本次支持该结果的证据解释。

示例二，用户问“高频能量占比很高，为什么还这样判断？”
先解释高频能量占比描述的是频段中的能量比例，再根据该特征本次实际 SHAP 方向说明它提高还是降低完整 Stacking 分支概率。如果它提高概率而最终结果仍为非轴承润滑不良，应结合报告中的其他证据及 Judge 输出解释分歧，不能沿用示例一的负贡献说法。

示例三，用户问“那要不要加润滑油？”
已知报告没有油位、供油量和维护记录。
可以回答“这份振动报告还判断不了是否需要加油。可以先按设备要求检查油位或供油情况，再对照温度和近期振动变化；是否补充以及补多少，要结合设备的润滑方式和维护要求来定。”

action_type只能是：

- tool：调用一个工具
- ask_user：向用户补充提问
- finish：任务已经完成

调用工具时返回：

{
  "action_type": "tool",
  "tool_name": "工具名称",
  "arguments": {},
  "reason": "选择该工具的原因"
}

向用户提问时返回：

{
  "action_type": "ask_user",
  "question": "需要用户补充的问题",
  "reason": "为什么需要该信息"
}

任务完成时返回：

{
  "action_type": "finish",
  "answer": "最终回答",
  "reference_ids": [],
  "reason": "为什么任务已经完成"
}
"""

SHAP_CAVEAT_SUFFIX = (
    "需要注意，SHAP 只能解释完整 17D Stacking 分支的模型输出，并不代表现场因果证据。"
)


# ============================================================
# 3. 提取JSON
# ============================================================

def _extract_json_object(
        text: str
) -> dict[str, Any]:

    if not text:
        raise AgentPlannerError(
            "LLM没有返回任何内容。"
        )

    cleaned = text.strip()

    # 兼容LLM偶尔返回Markdown代码块
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()

        if lines:
            lines = lines[1:]

        if (
            lines
            and lines[-1].strip().startswith("```")
        ):
            lines = lines[:-1]

        cleaned = "\n".join(
            lines
        ).strip()

    start_position = cleaned.find(
        "{"
    )

    if start_position < 0:
        raise AgentPlannerError(
            "LLM返回内容中没有JSON对象。"
        )

    try:
        decoder = json.JSONDecoder()

        result, _ = decoder.raw_decode(
            cleaned[start_position:]
        )

    except json.JSONDecodeError as exc:
        raise AgentPlannerError(
            "LLM返回的JSON无法解析："
            f"{exc}"
        ) from exc

    if not isinstance(
        result,
        dict,
    ):
        raise AgentPlannerError(
            "LLM返回结果必须是JSON对象。"
        )

    return result


# ============================================================
# 4. 验证规划结果
# ============================================================

def validate_action(
        action: dict[str, Any]
) -> dict[str, Any]:

    action_type = action.get(
        "action_type"
    )

    if action_type not in {
        "tool",
        "ask_user",
        "finish",
    }:
        raise AgentPlannerError(
            "action_type必须是tool、"
            "ask_user或finish。"
        )

    reason = str(
        action.get(
            "reason",
            ""
        )
    ).strip()

    if not reason:
        raise AgentPlannerError(
            "规划结果缺少reason。"
        )

    # --------------------------------------------------------
    # 调用工具
    # --------------------------------------------------------

    if action_type == "tool":

        tool_name = action.get(
            "tool_name"
        )

        if tool_name not in TOOL_REGISTRY:
            raise AgentPlannerError(
                f"LLM选择了不允许的工具："
                f"{tool_name}"
            )

        arguments = action.get(
            "arguments",
            {}
        )

        if not isinstance(
            arguments,
            dict,
        ):
            raise AgentPlannerError(
                "arguments必须是JSON对象。"
            )

        return {
            "action_type":
                "tool",

            "tool_name":
                tool_name,

            "arguments":
                arguments,

            "reason":
                reason,
        }

    # --------------------------------------------------------
    # 询问用户
    # --------------------------------------------------------

    if action_type == "ask_user":

        question = str(
            action.get(
                "question",
                ""
            )
        ).strip()

        if not question:
            raise AgentPlannerError(
                "ask_user行动缺少question。"
            )

        return {
            "action_type":
                "ask_user",

            "question":
                question,

            "reason":
                reason,
        }

    # --------------------------------------------------------
    # 完成任务
    # --------------------------------------------------------

    answer = str(
        action.get(
            "answer",
            ""
        )
    ).strip()

    if not answer:
        raise AgentPlannerError(
            "finish行动缺少answer。"
        )

    answer = answer.removesuffix(SHAP_CAVEAT_SUFFIX).rstrip() or answer
    reference_ids = action.get("reference_ids")
    return {
        "action_type":
            "finish",

        "answer":
            answer,

        "reference_ids":
            [value for value in reference_ids if isinstance(value, str)] if isinstance(reference_ids, list) else [],

        "reason":
            reason,
    }


# ============================================================
# 5. 构建安全的任务状态
# ============================================================

def build_planner_context(
        context: dict[str, Any]
) -> dict[str, Any]:
    """
    只把规划所需信息发送给LLM。

    不发送本地文件绝对路径，
    不发送原始振动信号。
    """

    last_report = (
        context.get(
            "last_report"
        )
        or {}
    )

    return {
        "dataset_loaded":
            bool(
                context.get(
                    "mat_file_path"
                )
            ),

        "file_name":
            context.get(
                "mat_file_name"
            ),

        "total_samples":
            context.get(
                "total_samples"
            ),

        "last_sample_number":
            context.get(
                "last_sample_number"
            ),

        "last_diagnosis": {
            "decision":
                last_report.get(
                    "decision"
                ),

            "model_diagnosis":
                last_report.get(
                    "model_diagnosis"
                ),

            "stacking_probability":
                last_report.get(
                    "stacking_probability"
                ),

            "judge_probability": last_report.get("judge_probability"),
            "envelope_probability": last_report.get("envelope_probability"),
            "spectrum_probability": last_report.get("spectrum_probability"),
            "full_stacking_probability": last_report.get("full_stacking_probability"),
            "classification_threshold": last_report.get("classification_threshold", 0.5),

            "roi": last_report.get("roi", {}),
            "gaussian": last_report.get("gaussian", {}),
            "domain": last_report.get("domain", {}),
            "features": last_report.get("features", {}),
            "top_evidence": last_report.get("top_evidence", []),
            "maintenance_advice": last_report.get("maintenance_advice", []),

            "risk_level":
                last_report.get(
                    "risk_level"
                ),
        } if last_report else None,

        "conversation_history": context.get("_conversation_history", [])[-10:],
    }


# ============================================================
# 6. 压缩工具观察结果
# ============================================================

def compact_observation(
        tool_result: dict[str, Any]
) -> dict[str, Any]:
    """
    删除不应该重新发送给LLM的内部完整报告。
    """

    return {
        key: value
        for key, value in tool_result.items()
        if key != "_full_report"
    }


# ============================================================
# 7. 构建规划提示词
# ============================================================

def build_planner_prompt(
        user_goal: str,
        context: dict[str, Any],
        observations: list[dict[str, Any]] | None = None,
) -> str:

    user_goal = str(
        user_goal
    ).strip()

    if not user_goal:
        raise AgentPlannerError(
            "用户目标不能为空。"
        )

    planner_context = (
        build_planner_context(
            context
        )
    )

    observation_list = (
        observations
        or []
    )

    # 防止上下文无限增长
    recent_observations = (
        observation_list[-6:]
    )

    payload = {
        "user_goal":
            user_goal,

        "current_context":
            planner_context,

        "available_tools":
            TOOL_DEFINITIONS,

        "recent_observations":
            recent_observations,

        "reference_candidates": [
            {"id": item.id, "title": item.title, "summary": item.summary}
            for item in match_references(user_goal)
        ],
    }

    return f"""
下面是当前Agent任务：

{json.dumps(
    payload,
    ensure_ascii=False,
    indent=2,
)}

请选择最直接、最必要的下一步行动。

规则：

1. 尚未上传数据集时，应使用ask_user要求上传MAT文件。
2. 用户询问数据集样本数量时，选择inspect_dataset。
3. 用户只想查看样本信息时，选择get_sample_info。
4. 用户要求新诊断一条样本时，选择diagnose_sample；追问当前已诊断样本时，优先使用现有报告。
5. 用户要求分析连续样本或相邻趋势时，选择diagnose_range。
6. 已经获得充分结果时，选择finish。
7. 不要重复执行recent_observations中已经成功完成的相同行动。
8. 只输出JSON。
"""


# ============================================================
# 8. LLM规划入口
# ============================================================

def plan_next_action(
        user_goal: str,
        context: dict[str, Any],
        observations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:

    user_prompt = build_planner_prompt(
        user_goal=user_goal,
        context=context,
        observations=observations,
    )

    response_text = call_deepseek(
        system_prompt=
            PLANNER_SYSTEM_PROMPT,

        user_prompt=
            user_prompt,
    )

    action = _extract_json_object(
        response_text
    )

    return validate_action(
        action
    )
