"""Canonical model / harness identifiers for the TB2 panel.

Model ids are lower-case slugs with a dotted version, e.g. `claude-opus-4.6`,
`gpt-5.3-codex`, `gemini-3.1-pro-preview`. Normalization only merges spellings
of the SAME model (case, `-`/`.`, provider prefixes, `@provider` suffixes,
snapshot dates, `:cloud` serving tags). Distinct versions such as
`claude-opus-4.5` vs `claude-opus-4.6` or `gpt-5.2` vs `gpt-5.2-codex` are
never merged; `tests/test_phase1_data.py` checks this.

Harness ids are merged only when the Harbor metadata / config shows the same
agent (same import path or same agent name, differing only in case or
punctuation), or when the yoonholee trial names coincide with a Harbor
submission (identical runs). The full mapping and its evidence is exported to
outputs/phase1/alias_table.csv by graph_audit.py.
"""
from __future__ import annotations

import re

import pandas as pd

MULTI_PREFIX = "multi:"

# --- models -----------------------------------------------------------------
_PROVIDER_PREFIX = re.compile(
    r"^(?:anthropic|openai|google|vertex_ai|gemini|deepseek|minimax|z-ai|zai|moonshotai|qwen|"
    r"together_ai|fireworks_ai|accounts/fireworks/models|litellm_proxy|hosted_vllm|llamacpp|"
    r"openrouter|xai|ollama|kimi|ucsb-surfi)[/:]", re.I)

# Explicit spellings that the generic rules cannot resolve.
_MODEL_OVERRIDES = {
    "opus": "claude-opus-4.6",            # WozCode config; metadata.yaml says claude-opus-4-6
    "aurora-01-21": "claude-opus-4.6",    # Droid config codename; metadata.yaml + folder say Opus 4.6
    "deepseek-chat": "deepseek-v3.2",     # Terminus2__DeepSeek-V3.2 config; metadata.yaml says v3.2
    "qwen3-coder-modelscope": "qwen3-coder-480b-a35b",
    "glm-4p6": "glm-4.6",
    "gpt-oss-20b-rl": "gpt-oss-20b-rl-afterquery",   # AfterQuery RL fine-tune, distinct weights
    "afterquery-gpt-oss-20b": "gpt-oss-20b-rl-afterquery",
    "gpt-3.5-codex": "gpt-5.3-codex",     # LemonCode metadata typo; its config says openai/gpt5.3-codex
}


def canon_model(raw: str | None) -> str:
    """Map one raw model string to a canonical model_id ('' if empty)."""
    if raw is None:
        return ""
    s = str(raw).strip()
    if not s or s.lower() in {"none", "nan"}:
        return ""
    s = s.split("@")[0]                    # yoonholee '<model>@<provider>'
    for _ in range(3):
        s = _PROVIDER_PREFIX.sub("", s)
    s = s.lower().replace("_", "-").replace(" ", "-")
    s = re.sub(r":cloud$", "", s)
    s = re.sub(r"^ollama:|:cloud", "", s)
    s = re.sub(r"-instruct-fp8$|-fp8$", "", s)
    if s in _MODEL_OVERRIDES:
        return _MODEL_OVERRIDES[s]
    # Claude: claude-opus-4-6, claude-opus-4.6, opus-4.6, claude-4.6-opus, claude-opus-4-5-20251101
    m = re.match(r"^(?:claude-)?(opus|sonnet|haiku)-(\d)[-.](\d)(?:-\d{8})?$", s) or \
        re.match(r"^claude-(\d)[-.](\d)-(opus|sonnet|haiku)$", s)
    if m:
        g = m.groups()
        fam, a, b = (g[0], g[1], g[2]) if g[0].isalpha() else (g[2], g[0], g[1])
        return f"claude-{fam}-{a}.{b}"
    # GPT: gpt5.1-codex-mini, gpt-5.3-codex, gpt-5-mini, gpt-oss-120b
    m = re.match(r"^gpt-?(5(?:\.\d)?)(-codex(?:-max|-mini)?|-mini|-nano)?$", s)
    if m:
        return f"gpt-{m.group(1)}{m.group(2) or ''}"
    if re.match(r"^gpt-oss-(120b|20b)$", s):
        return s
    # Gemini
    m = re.match(r"^gemini-(\d(?:\.\d)?)-(pro|flash)(-preview)?$", s)
    if m:
        ver, fam, prev = m.groups()
        if ver.startswith("3"):
            return f"gemini-{ver}-{fam}-preview"
        return f"gemini-{ver}-{fam}"
    # GLM / MiniMax / Kimi / Grok / Qwen / DeepSeek
    m = re.match(r"^glm-(\d)(?:[.p](\d))?$", s)
    if m:
        return f"glm-{m.group(1)}" + (f".{m.group(2)}" if m.group(2) else "")
    m = re.match(r"^minimax-m(\d)(?:[.-](\d))?(-highspeed)?$", s)
    if m:
        return f"minimax-m{m.group(1)}" + (f".{m.group(2)}" if m.group(2) else "") + (m.group(3) or "")
    m = re.match(r"^kimi-k(\d)(?:[.-](\d))?(-instruct-0905|-thinking)?$", s)
    if m:
        return f"kimi-k{m.group(1)}" + (f".{m.group(2)}" if m.group(2) else "") + (m.group(3) or "")
    if re.match(r"^grok-4-0709$", s):
        return "grok-4"
    m = re.match(r"^qwen3-coder-480b(?:-a35b)?(?:-instruct)?$", s)
    if m:
        return "qwen3-coder-480b-a35b"
    m = re.match(r"^deepseek-v(\d)\.(\d)$", s)
    if m:
        return s
    return s


def canon_model_list(raws: list[str]) -> str:
    ids = sorted({canon_model(r) for r in raws if canon_model(r)})
    if len(ids) == 1:
        return ids[0]
    return MULTI_PREFIX + "+".join(ids)


# --- harnesses --------------------------------------------------------------
# Harbor submission folder agent part -> canonical harness id. Merges are only
# listed where metadata/config show the same agent.
_HARBOR_HARNESS = {
    "terminus2": "terminus-2",            # Terminus 2 (Terminal Bench); config agent 'terminus-2'
    "terminus-2": "terminus-2",           # AfterQuery run; config agent 'terminus-2'
    "terminus-kira": "terminus-kira",     # eval key / class terminus-3-3:Terminus33
    "droid": "droid",                     # Factory Droid
    "gemini-cli": "gemini-cli",
    "claudecode": "claude-code",          # config agent 'claude-code'
    "codebrain-1": "codebrain-1",         # RuleyAgent (yoonholee 'ruley')
    "codebrain-1.5": "codebrain-1.5",     # distinct release of the same vendor harness
    "opensage": "opensage",               # SageAgent (yoonholee 'sage')
    "deep-agents": "deep-agents",         # yoonholee 'deepagent-harbor'
    "simple-codex": "simple-codex",       # yoonholee 'simple_codex'
    "dakou": "dakou",                     # config agent 'aone-agent'
    "wozcode": "wozcode",                 # WOZCODE / WozCode: same WozCodePluginAgent class
}

# yoonholee `agent` -> canonical harness id (only where trial names coincide
# with a Harbor submission, or the agent is the same named harness).
_YH_HARNESS = {
    "factory droid": "droid",
    "ruley": "codebrain-1",
    "sage": "opensage",
    "deepagent-harbor": "deep-agents",
    "simple_codex": "simple-codex",
    "aone-agent": "dakou",
    "terminus-3-3": "terminus-kira",
    "claude-code-enhanced": "crux",
    "final": "maya",
    "junie": "junie-cli",
}


def _slug(s: str) -> str:
    s = s.strip().lower().replace("_", "-").replace(" ", "-")
    return re.sub(r"-+", "-", s)


def split_submission(sub: str) -> tuple[str, str]:
    """'<agent>__<model>' (some folders use a single '_')."""
    if "__" in sub:
        a, m = sub.split("__", 1)
    else:
        a, m = sub.split("_", 1)
    return a, m


def canon_harness_harbor(sub: str) -> str:
    a = _slug(split_submission(sub)[0])
    return _HARBOR_HARNESS.get(a, a)


def canon_harness_yh(agent: str) -> str:
    a = str(agent).strip().lower()
    return _YH_HARNESS.get(a, _slug(a))


# --- table-level --------------------------------------------------------------
def harbor_model_id(sub: str, md_models: list[str], cfg_model: str, eval_model: str) -> tuple[str, str]:
    """Resolve the canonical model for one Harbor submission (and the rule used).

    Priority: multi-model metadata -> folder model part (if it parses to a
    known family) -> metadata.yaml model -> eval-key / config model.
    """
    folder_model = split_submission(sub)[1]
    if len([m for m in md_models if m]) > 1 or folder_model.lower() == "multiple":
        if folder_model.lower() == "multiple":
            return MULTI_PREFIX + "undisclosed", "multi_model_undisclosed"
        return canon_model_list(md_models), "multi_model_metadata"
    f = canon_model(folder_model)
    if _is_known(f):
        return f, "folder"
    if md_models and _is_known(canon_model(md_models[0])):
        return canon_model(md_models[0]), "metadata"
    for c in (eval_model, cfg_model):
        if _is_known(canon_model(c)):
            return canon_model(c), "eval_or_config"
    return f or canon_model(md_models[0] if md_models else cfg_model), "fallback"


_KNOWN = re.compile(r"^(claude-(opus|sonnet|haiku)-\d\.\d|gpt-5(\.\d)?(-codex(-max|-mini)?|-mini|-nano)?|"
                    r"gpt-oss-(120b|20b)|gpt-oss-20b-rl-afterquery|gemini-\d(\.\d)?-(pro|flash)(-preview)?|"
                    r"glm-\d(\.\d)?|minimax-m\d(\.\d)?(-highspeed)?|kimi-k\d(\.\d)?.*|grok-.*|"
                    r"qwen.*|deepseek-v\d\.\d|termigen-32b)$")


def _is_known(mid: str) -> bool:
    return bool(mid) and bool(_KNOWN.match(mid))


def add_canonical_ids(df: pd.DataFrame, subs: pd.DataFrame | None = None) -> pd.DataFrame:
    """Add model_raw / harness_raw / model_id / harness_id / model_id_rule."""
    df = df.copy()
    is_yh = df["submission_id"].str.startswith("yoonholee::")
    if subs is None:
        from src.data.parse_harbor import INTERIM
        subs = pd.read_parquet(INTERIM / "harbor_submissions.parquet")
    md = subs.set_index("submission_id")["md_model_names"].to_dict()
    out_m, out_rule, out_h, raw_m, raw_h = [], [], [], [], []
    cache: dict[tuple, tuple[str, str]] = {}
    for sub, yh, cfgm, evm, agent_yh, model_yh in zip(
            df["submission_id"], is_yh, df["model_cfg"].fillna(""), df["model_eval"].fillna(""),
            df["agent_eval"].fillna(""), df["model_eval"].fillna("")):
        if yh:
            raw_m.append(model_yh)
            raw_h.append(agent_yh)
            out_m.append(canon_model(model_yh))
            out_rule.append("yoonholee_model")
            out_h.append(canon_harness_yh(agent_yh))
            continue
        key = (sub, cfgm, evm)
        if key not in cache:
            mds = [m for m in str(md.get(sub, "")).split("|") if m and m != "None"]
            cache[key] = harbor_model_id(sub, mds, cfgm, evm)
        mid, rule = cache[key]
        a, fm = split_submission(sub)
        raw_m.append(fm)
        raw_h.append(a)
        out_m.append(mid)
        out_rule.append(rule)
        out_h.append(canon_harness_harbor(sub))
    df["model_raw"] = raw_m
    df["harness_raw"] = raw_h
    df["model_id"] = out_m
    df["model_id_rule"] = out_rule
    df["harness_id"] = out_h
    df["is_multi_model"] = df["model_id"].str.startswith(MULTI_PREFIX)
    return df
